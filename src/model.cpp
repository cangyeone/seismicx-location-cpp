#include "model.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <mutex>
#include <numbers>
#include <stdexcept>

#include <proj.h>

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

const geod_geodesic& wgs84() {
    static const auto geodesic = [] {
        geod_geodesic result{};
        geod_init(&result, 6378137.0, 1.0 / 298.257223563);
        return result;
    }();
    return geodesic;
}

double checked_number(const Json& value, const char* field, double minimum, double maximum) {
    if (!value.is_number()) throw std::invalid_argument(std::string(field) + " must be numeric");
    const auto n = value.get<double>();
    if (!std::isfinite(n) || n < minimum || n > maximum) {
        throw std::invalid_argument(std::string(field) + " is out of range");
    }
    return n;
}

constexpr double unbounded = std::numeric_limits<double>::max();

std::optional<Range> domain_range(const Json& domain, const char* key, double minimum, double maximum,
                                  bool wrapping = false) {
    if (!domain.contains(key)) return std::nullopt;
    const auto& value = domain.at(key);
    if (!value.is_array() || value.size() != 2) {
        throw std::invalid_argument(std::string(key) + " must be an array with two bounds");
    }
    Range bounds{checked_number(value[0], key, minimum, maximum), checked_number(value[1], key, minimum, maximum)};
    if (!wrapping && bounds[0] > bounds[1]) throw std::invalid_argument(std::string(key) + " bounds are reversed");
    return bounds;
}

bool in_range(const std::optional<Range>& bounds, double value) {
    return !bounds || (value >= (*bounds)[0] && value <= (*bounds)[1]);
}

bool in_longitude(const std::optional<Range>& bounds, double lon) {
    if (!bounds) return true;
    const auto allowed = [&](double x) {
        return (*bounds)[0] <= (*bounds)[1] ? in_range(bounds, x) : x >= (*bounds)[0] || x <= (*bounds)[1];
    };
    return allowed(lon) || (std::abs(lon) == 180 && allowed(-lon));
}

Json checked_domain(const Json& metadata, const Json& manifest) {
    Json result = Json::object();
    for (const auto* key : {"source_depth_km", "station_depth_km", "distance_km", "projected_x_km", "projected_y_km"}) {
        if (metadata.contains(key)) result[key] = metadata.at(key);
    }
    if (metadata.contains("training_xy_km_limit")) {
        result["projected_xy_limit_km"] = metadata.at("training_xy_km_limit");
    }
    if (manifest.is_null()) return result;
    const auto& domain = manifest.at("domain");
    if (!domain.is_object()) throw std::invalid_argument("model domain must be an object");
    for (auto item = domain.begin(); item != domain.end(); ++item) {
        const auto& key = item.key();
        if (key != "longitude_deg" && key != "latitude_deg" && key != "source_depth_km" &&
            key != "station_depth_km" && key != "distance_km" && key != "projected_xy_limit_km" &&
            key != "projected_x_km" && key != "projected_y_km") {
            throw std::invalid_argument("unknown model domain field: " + key);
        }
        if (result.contains(key)) {
            const auto& embedded = result.at(key);
            if (key == "projected_xy_limit_km") {
                if (checked_number(*item, key.c_str(), 0, unbounded) > embedded.get<double>()) {
                    throw std::invalid_argument("model domain cannot widen ONNX " + key);
                }
            } else {
                const auto limits = domain_range(domain, key.c_str(), -unbounded, unbounded).value();
                if (limits[0] < embedded.at(0).get<double>() || limits[1] > embedded.at(1).get<double>()) {
                    throw std::invalid_argument("model domain cannot widen ONNX " + key);
                }
            }
        }
        result[key] = *item;
    }
    return result;
}

double mae_value(const Json& value) {
    if (value.is_null()) return 0;
    return checked_number(value, "travel_time_error_s.mae", 0, unbounded);
}

} // namespace

Json read_json_file(const std::filesystem::path& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot open JSON file: " + path.string());
    try {
        return Json::parse(stream);
    } catch (const Json::parse_error& error) {
        throw std::invalid_argument(path.string() + ": " + error.what());
    }
}

struct Projection::ProjectedCrs {
    std::unique_ptr<PJ_CONTEXT, decltype(&proj_context_destroy)> context{proj_context_create(), proj_context_destroy};
    std::unique_ptr<PJ, decltype(&proj_destroy)> transform{nullptr, proj_destroy};
    mutable std::mutex lock;
    double to_m = 0;

    explicit ProjectedCrs(const std::string& target) {
        if (!context) throw std::runtime_error("cannot initialize PROJ");
        std::unique_ptr<PJ, decltype(&proj_destroy)> crs{proj_create(context.get(), target.c_str()), proj_destroy};
        if (!crs || proj_get_type(crs.get()) != PJ_TYPE_PROJECTED_CRS) {
            throw std::invalid_argument("projection.crs must be a PROJ projected CRS");
        }
        std::unique_ptr<PJ, decltype(&proj_destroy)> axes{
            proj_crs_get_coordinate_system(context.get(), crs.get()), proj_destroy};
        auto get_axis_factor = [&](int axis, double& factor) {
            return proj_cs_get_axis_info(context.get(), axes.get(), axis, nullptr, nullptr, nullptr,
                                         &factor, nullptr, nullptr, nullptr);
        };
        double y_to_m = 0;
        if (!axes || proj_cs_get_axis_count(context.get(), axes.get()) != 2 ||
            !get_axis_factor(0, to_m) || !get_axis_factor(1, y_to_m) || !(to_m > 0) || to_m != y_to_m) {
            throw std::invalid_argument("projection.crs must have two horizontal axes with identical linear units");
        }
        std::unique_ptr<PJ, decltype(&proj_destroy)> raw{
            proj_create_crs_to_crs(context.get(), "EPSG:4326", target.c_str(), nullptr), proj_destroy};
        if (raw) transform.reset(proj_normalize_for_visualization(context.get(), raw.get()));
        if (!transform) throw std::invalid_argument("cannot create a PROJ transform for projection.crs");
    }

    PJ_COORD project(PJ_DIRECTION direction, double x, double y) const {
        const std::scoped_lock guard(lock);
        proj_errno_reset(transform.get());
        const auto value = proj_trans(transform.get(), direction, proj_coord(x, y, 0, 0));
        if (proj_errno(transform.get()) || !std::isfinite(value.xy.x) || !std::isfinite(value.xy.y)) {
            throw std::invalid_argument("coordinate cannot be transformed by projection.crs");
        }
        return value;
    }
};

Projection::Projection(const Json& config) {
    const std::string type = config.at("type");
    const std::string units = config.at("units");
    if (type == "geographic" && units == "degrees") return;
    if ((type != "aeqd" && type != "proj") || (units != "km" && units != "m")) {
        throw std::invalid_argument("projection must be geographic/degrees, aeqd/km or m, or proj/km or m");
    }
    scale_ = units == "km" ? 0.001 : 1;
    if (type == "proj") {
        crs_ = std::make_shared<ProjectedCrs>(config.at("crs").get<std::string>());
        return;
    }
    lon0_ = config.at("lon0");
    lat0_ = config.at("lat0");
    if (!std::isfinite(lon0_) || !std::isfinite(lat0_) || std::abs(lon0_) > 180 || std::abs(lat0_) > 90) {
        throw std::invalid_argument("invalid AEQD projection center");
    }
    geodesic_ = wgs84();
    if (config.contains("radius_km")) {
        const double radius = config.at("radius_km");
        if (!std::isfinite(radius) || radius <= 0 || radius > std::numeric_limits<double>::max() / 1000) {
            throw std::invalid_argument("invalid projection radius");
        }
        geod_init(&*geodesic_, radius * 1000, 0);
    }
}

std::array<double, 3> Projection::forward(Point point) const {
    if (crs_) {
        const auto p = crs_->project(PJ_FWD, point.lon, point.lat);
        return {p.xy.x * crs_->to_m * scale_, p.xy.y * crs_->to_m * scale_, point.z_km * scale_ * 1000};
    }
    if (!geodesic_) return {point.lon, point.lat, point.z_km};
    double distance, azimuth;
    geod_inverse(&*geodesic_, lat0_, lon0_, point.lat, point.lon, &distance, &azimuth, nullptr);
    if (!std::isfinite(distance) || !std::isfinite(azimuth)) {
        throw std::invalid_argument("cannot project coordinate with the model's AEQD projection");
    }
    return {distance * std::sin(azimuth * radians) * scale_,
            distance * std::cos(azimuth * radians) * scale_, point.z_km * scale_ * 1000};
}

Point Projection::inverse(double x, double y, double depth) const {
    if (crs_) {
        const auto p = crs_->project(PJ_INV, x / (crs_->to_m * scale_), y / (crs_->to_m * scale_));
        return {p.xy.x, p.xy.y, depth};
    }
    if (!geodesic_) return {x, y, depth};
    double lat, lon;
    geod_direct(&*geodesic_, lat0_, lon0_, std::atan2(x, y) / radians, std::hypot(x, y) / scale_,
                &lat, &lon, nullptr);
    if (!std::isfinite(lat) || !std::isfinite(lon)) {
        throw std::invalid_argument("cannot inverse-project search coordinate");
    }
    return {lon, lat, depth};
}

Model::Model(const std::filesystem::path& path, std::string requested) : session_(nullptr) {
    const auto manifest = path.extension() == ".json" ? read_json_file(path) : Json(nullptr);
    auto onnx_path = path;
    if (path.extension() == ".json") {
        if (!manifest.is_object() || manifest.at("version") != 1) {
            throw std::invalid_argument("unsupported model JSON version");
        }
        const auto file_name = manifest.at("onnx").get<std::string>();
        const std::filesystem::path file(std::u8string(file_name.begin(), file_name.end()));
        if (file.empty() || file.extension() != ".onnx") {
            throw std::invalid_argument("model JSON onnx must name an .onnx file");
        }
        onnx_path = path.parent_path() / file;
    }
    session_ = open_selected_session(onnx_path, requested, device_);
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
    const auto& projection = metadata_.at("projection");
    if (!manifest.is_null()) {
        for (const auto* key : {"projection", "phases", "station_z"}) {
            if (manifest.at(key) != metadata_.at(key)) {
                throw std::invalid_argument(std::string("model JSON ") + key + " does not match ONNX metadata");
            }
        }
    }
    projection_ = std::make_unique<Projection>(projection);
    const auto domain = checked_domain(metadata_, manifest);
    longitude_ = domain_range(domain, "longitude_deg", -180, 180, true);
    latitude_ = domain_range(domain, "latitude_deg", -90, 90);
    source_depth_ = domain_range(domain, "source_depth_km", 0, unbounded);
    station_depth_ = domain_range(domain, "station_depth_km", -unbounded, unbounded);
    distance_ = domain_range(domain, "distance_km", 0, unbounded);
    projected_x_km_ = domain_range(domain, "projected_x_km", -unbounded, unbounded);
    projected_y_km_ = domain_range(domain, "projected_y_km", -unbounded, unbounded);
    if (projected_x_km_ || projected_y_km_ || domain.contains("projected_xy_limit_km")) {
        if (projection.at("type") == "geographic") {
            throw std::invalid_argument("projected bounds require a projected model");
        }
        projected_units_per_km_ = projection.at("units") == "m" ? 1000 : 1;
    }
    if (domain.contains("projected_xy_limit_km")) {
        projected_xy_limit_km_ = checked_number(domain.at("projected_xy_limit_km"), "projected_xy_limit_km", 0, unbounded);
    }
    if (metadata_.contains("earth_radius_km")) {
        earth_radius_km_ = checked_number(metadata_.at("earth_radius_km"), "earth_radius_km", 1, unbounded);
    } else if (projection.contains("radius_km")) {
        earth_radius_km_ = projection.at("radius_km").get<double>();
    }
    const auto errors = manifest.is_null() ? Json::object() : manifest.at("travel_time_error_s");
    if (!errors.is_object()) throw std::invalid_argument("travel_time_error_s must be an object");
    const auto phase_errors = errors.value("phase_mae", Json::object());
    if (!phase_errors.is_object()) throw std::invalid_argument("phase_mae must be an object");
    for (auto phase = phase_errors.begin(); phase != phase_errors.end(); ++phase) {
        if (!std::count(phases_.begin(), phases_.end(), phase.key())) {
            throw std::invalid_argument("phase_mae contains a phase absent from the ONNX: " + phase.key());
        }
    }
    const auto overall = errors.value("mae", Json(nullptr));
    const auto overall_mae = mae_value(overall);
    for (const auto& phase : phases_) {
        const auto value = phase_errors.value(phase, Json(nullptr));
        phase_mae_.push_back(value.is_null() ? overall_mae : mae_value(value));
    }
    metadata_["domain"] = domain;
    metadata_["travel_time_error_s"] = errors;
    metadata_["onnx"] = onnx_path.filename().string();
    for (const auto* field : {"distance_km", "source_depth_km", "station_depth_km"}) {
        if (domain.contains(field)) metadata_[field] = domain.at(field);
    }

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

Coordinates Model::coordinates(Point point, bool source) const {
    if (!in_longitude(longitude_, point.lon)) return {{}, "longitude_out_of_range"};
    if (!in_range(latitude_, point.lat)) return {{}, "latitude_out_of_range"};
    if (!in_range(source ? source_depth_ : station_depth_, point.z_km)) {
        return {{}, source ? "source_depth_out_of_range" : "station_depth_out_of_range"};
    }
    if (!source && station_z_ == "zero") point.z_km = 0;
    if (!source && station_z_ == "elevation") point.z_km = -point.z_km;
    try {
        const auto xyz = projection_->forward(point);
        const double x_km = xyz[0] / projected_units_per_km_, y_km = xyz[1] / projected_units_per_km_;
        if (!in_range(projected_x_km_, x_km) || !in_range(projected_y_km_, y_km) ||
            (projected_xy_limit_km_ && std::max(std::abs(x_km), std::abs(y_km)) > *projected_xy_limit_km_)) {
            return {{}, "projected_xy_out_of_range"};
        }
        return {as_float(xyz), nullptr};
    } catch (const std::invalid_argument&) {
        return {{}, "projection_failed"};
    }
}

const char* Model::distance_issue(Point source, Point station) const {
    if (!distance_) return nullptr;
    double km;
    if (earth_radius_km_) {
        const auto sine_lat = std::sin((station.lat - source.lat) * radians / 2);
        const auto sine_lon = std::sin((station.lon - source.lon) * radians / 2);
        const auto hav = sine_lat * sine_lat +
                         std::cos(source.lat * radians) * std::cos(station.lat * radians) * sine_lon * sine_lon;
        km = 2 * *earth_radius_km_ * std::asin(std::sqrt(std::clamp(hav, 0.0, 1.0)));
    } else {
        double meters;
        geod_inverse(&wgs84(), source.lat, source.lon, station.lat, station.lon, &meters, nullptr, nullptr);
        km = meters / 1000;
    }
    constexpr double rounding_tolerance_km = 1e-8;
    return km < (*distance_)[0] - rounding_tolerance_km || km > (*distance_)[1] + rounding_tolerance_km
               ? "epicentral_distance_out_of_range" : nullptr;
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
