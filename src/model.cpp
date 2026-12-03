#include "model.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <numbers>
#include <sstream>
#include <stdexcept>

namespace seismicx::detail {
namespace {

constexpr double radians = std::numbers::pi / 180;

std::string pick_device(const std::string& requested) {
    const auto devices = Model::available_devices();
    auto has = [&](const std::string& device) {
        return std::find(devices.begin(), devices.end(), device) != devices.end();
    };
    if (requested == "cuda" || requested.starts_with("cuda:")) {
        const std::string index = requested == "cuda" ? "0" : requested.substr(5);
        int id = -1;
        const auto [end, error] = std::from_chars(index.data(), index.data() + index.size(), id);
        if (error != std::errc{} || end != index.data() + index.size() || id < 0) {
            throw std::invalid_argument("device must be cuda or cuda:<nonnegative index>");
        }
        if (!has("cuda")) throw std::runtime_error("ONNX Runtime has no CUDA execution provider");
        return "cuda:" + std::to_string(id);
    }
    if (requested != "cpu" && requested != "coreml") {
        throw std::invalid_argument("device must be cpu, cuda[:index], coreml, or auto");
    }
    if (!has(requested)) throw std::runtime_error("ONNX Runtime has no " + requested + " execution provider");
    return requested;
}

Ort::Session open_session(const std::filesystem::path& path, const std::string& device) {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "seismicx-location");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(2);
    options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    if (device.starts_with("cuda:")) {
        OrtCUDAProviderOptions cuda;
        cuda.device_id = std::stoi(device.substr(5));
        options.AppendExecutionProvider_CUDA(cuda);
    } else if (device == "coreml") {
        options.AppendExecutionProvider("CoreML", {{"MLComputeUnits", "ALL"}});
    }
    return Ort::Session(env, path.c_str(), options);
}

Ort::Session open_selected_session(const std::filesystem::path& path, const std::string& requested,
                                   std::string& selected) {
    if (requested != "auto") {
        selected = pick_device(requested);
        return open_session(path, selected);
    }
    auto devices = Model::available_devices();
    for (const auto* name : {"cuda", "coreml"}) {
        if (std::find(devices.begin(), devices.end(), name) == devices.end()) continue;
        try {
            selected = pick_device(name);
            return open_session(path, selected);
        } catch (const Ort::Exception&) {
            // A provider may be built into ORT while its driver is unavailable.
        }
    }
    selected = "cpu";
    return open_session(path, selected);
}

void verify_tensor(const Ort::TypeInfo& info, const std::string& name, std::int64_t width) {
    const auto tensor = info.GetTensorTypeAndShapeInfo();
    const auto shape = tensor.GetShape();
    if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        shape.size() != 2 || shape[0] >= 0 || shape[1] != width) {
        throw std::runtime_error("invalid ONNX tensor " + name + ": expected float32 [N," +
                                 std::to_string(width) + "] with dynamic N");
    }
}

XYZ as_float(const std::array<double, 3>& point) {
    XYZ result{};
    std::transform(point.begin(), point.end(), result.begin(), [](double x) {
        if (!std::isfinite(x) || std::abs(x) > std::numeric_limits<float>::max()) {
            throw std::invalid_argument("coordinate is outside the model's float32 range");
        }
        return static_cast<float>(x);
    });
    return result;
}

} // namespace

Projection::Projection(const Json& config) {
    const std::string type = config.at("type");
    const std::string units = config.at("units");
    if (type == "geographic" && units == "degrees") return;
    if (type != "aeqd" || (units != "km" && units != "m")) {
        throw std::invalid_argument("projection must be geographic/degrees or aeqd/km or aeqd/m");
    }
    scale_ = units == "km" ? 0.001 : 1;
    const double lon = config.at("lon0");
    const double lat = config.at("lat0");
    if (!std::isfinite(lon) || !std::isfinite(lat) || std::abs(lon) > 180 || std::abs(lat) > 90) {
        throw std::invalid_argument("invalid AEQD projection center");
    }
    std::ostringstream spec;
    spec.imbue(std::locale::classic());
    spec << std::setprecision(17) << "+proj=aeqd +lon_0=" << lon << " +lat_0=" << lat;
    if (config.contains("radius_km")) {
        const double radius = config.at("radius_km");
        if (!std::isfinite(radius) || radius <= 0) throw std::invalid_argument("invalid projection radius");
        spec << " +R=" << radius * 1000;
    } else {
        spec << " +ellps=WGS84";
    }
    spec << " +units=m";
    context_ = proj_context_create();
    if (!context_) throw std::runtime_error("could not initialize PROJ");
    // The generated projection supplies its ellipsoid or radius explicitly.
    // PROJ may still probe an unrelated database from the host environment.
    proj_log_level(context_, PJ_LOG_NONE);
    projection_ = proj_create(context_, spec.str().c_str());
    if (!projection_) {
        proj_context_destroy(context_);
        throw std::runtime_error("could not construct AEQD projection");
    }
}

Projection::~Projection() {
    if (projection_) proj_destroy(projection_);
    if (context_) proj_context_destroy(context_);
}

std::array<double, 3> Projection::forward(Point point) const {
    if (!projection_) return {point.lon, point.lat, point.z_km};
    std::scoped_lock lock(mutex_);
    proj_errno_reset(projection_);
    const auto result = proj_trans(projection_, PJ_FWD, proj_coord(point.lon * radians, point.lat * radians, 0, 0));
    if (proj_errno(projection_) || !std::isfinite(result.xy.x) || !std::isfinite(result.xy.y)) {
        throw std::invalid_argument("cannot project coordinate with the model's AEQD projection");
    }
    return {result.xy.x * scale_, result.xy.y * scale_, point.z_km * scale_ * 1000};
}

Point Projection::inverse(double x, double y, double depth) const {
    if (!projection_) return {x, y, depth};
    std::scoped_lock lock(mutex_);
    proj_errno_reset(projection_);
    const auto result = proj_trans(projection_, PJ_INV, proj_coord(x / scale_, y / scale_, 0, 0));
    if (proj_errno(projection_) || !std::isfinite(result.lp.lam) || !std::isfinite(result.lp.phi)) {
        throw std::invalid_argument("cannot inverse-project search coordinate");
    }
    return {std::remainder(result.lp.lam / radians, 360.0), result.lp.phi / radians, depth};
}

Model::Model(const std::filesystem::path& path, std::string requested)
    : session_(open_selected_session(path, requested, device_)) {
    Ort::AllocatorWithDefaultOptions alloc;
    const auto stored = session_.GetModelMetadata().LookupCustomMetadataMapAllocated("seismicx.model", alloc);
    if (!stored) throw std::invalid_argument("ONNX file has no seismicx.model metadata");
    metadata_ = Json::parse(stored.get());
    if (metadata_.at("version") != 1) throw std::invalid_argument("unsupported seismicx.model version");
    phases_ = metadata_.at("phases").get<std::vector<std::string>>();
    if (phases_.empty()) throw std::invalid_argument("model phases are empty");
    auto unique = phases_;
    std::sort(unique.begin(), unique.end());
    if (unique[0].empty() || std::adjacent_find(unique.begin(), unique.end()) != unique.end()) {
        throw std::invalid_argument("model phase names must be nonempty and unique");
    }
    station_z_ = metadata_.at("station_z");
    if (station_z_ != "depth" && station_z_ != "elevation" && station_z_ != "zero") {
        throw std::invalid_argument("unsupported station Z convention");
    }
    projection_ = std::make_unique<Projection>(metadata_.at("projection"));

    if (session_.GetInputCount() != 2 || session_.GetOutputCount() != 1) {
        throw std::invalid_argument("expected two model inputs and one output");
    }
    std::vector<std::string> inputs;
    for (std::size_t i = 0; i < 2; ++i) {
        inputs.emplace_back(session_.GetInputNameAllocated(i, alloc).get());
        verify_tensor(session_.GetInputTypeInfo(i), inputs.back(), 3);
    }
    std::sort(inputs.begin(), inputs.end());
    if (inputs != std::vector<std::string>{"source", "station"} ||
        std::string(session_.GetOutputNameAllocated(0, alloc).get()) != "travel_time_s") {
        throw std::invalid_argument("unexpected ONNX input or output names");
    }
    verify_tensor(session_.GetOutputTypeInfo(0), "travel_time_s", static_cast<std::int64_t>(phases_.size()));
}

XYZ Model::source(Point point) const { return as_float(projection_->forward(point)); }

XYZ Model::station(Point point) const {
    if (station_z_ == "zero") point.z_km = 0;
    if (station_z_ == "elevation") point.z_km = -point.z_km;
    return as_float(projection_->forward(point));
}

std::vector<float> Model::predict(std::span<const XYZ> sources, std::span<const XYZ> stations) const {
    if (sources.size() != stations.size()) throw std::invalid_argument("ONNX batch sizes differ");
    if (sources.empty()) return {};
    const std::array<std::int64_t, 2> shape{static_cast<std::int64_t>(sources.size()), 3};
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto flatten = [](std::span<const XYZ> points) {
        std::vector<float> values;
        values.reserve(points.size() * 3);
        for (const auto& point : points) values.insert(values.end(), point.begin(), point.end());
        return values;
    };
    auto source_values = flatten(sources), station_values = flatten(stations);
    auto tensor = [&](std::vector<float>& values) {
        return Ort::Value::CreateTensor<float>(memory, values.data(), values.size(), shape.data(), shape.size());
    };
    const std::array inputs{tensor(source_values), tensor(station_values)};
    const std::array names{"source", "station"};
    const std::array outputs{"travel_time_s"};
    auto values = session_.Run(Ort::RunOptions{nullptr}, names.data(),
        inputs.data(), inputs.size(), outputs.data(), outputs.size());
    const auto& output = values.front();
    const auto actual_shape = output.GetTensorTypeAndShapeInfo().GetShape();
    if (actual_shape != std::vector<std::int64_t>{shape[0], static_cast<std::int64_t>(phases_.size())}) {
        throw std::runtime_error("ONNX model returned unexpected travel-time shape");
    }
    const auto* first = output.GetTensorData<float>();
    return {first, first + sources.size() * phases_.size()};
}

std::vector<std::string> Model::available_devices() {
    const auto providers = Ort::GetAvailableProviders();
    std::vector<std::string> devices{"cpu"};
    if (std::find(providers.begin(), providers.end(), "CUDAExecutionProvider") != providers.end()) devices.emplace_back("cuda");
    if (std::find(providers.begin(), providers.end(), "CoreMLExecutionProvider") != providers.end()) devices.emplace_back("coreml");
    return devices;
}

} // namespace seismicx::detail
