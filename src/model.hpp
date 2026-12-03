#pragma once

#include <array>
#include <filesystem>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>
#include <proj.h>

namespace seismicx::detail {

using Json = nlohmann::json;
using XYZ = std::array<float, 3>;

struct Point {
    double lon;
    double lat;
    double z_km;
};

class Projection {
public:
    explicit Projection(const Json& config);
    ~Projection();
    Projection(const Projection&) = delete;
    Projection& operator=(const Projection&) = delete;

    std::array<double, 3> forward(Point point) const;
    Point inverse(double x, double y, double depth) const;

private:
    PJ_CONTEXT* context_ = nullptr;
    PJ* projection_ = nullptr;
    double scale_ = 1;
    mutable std::mutex mutex_;
};

class Model {
public:
    Model(const std::filesystem::path& path, std::string requested);

    const Json& metadata() const { return metadata_; }
    const std::string& device() const { return device_; }
    const std::vector<std::string>& phases() const { return phases_; }

    XYZ source(Point point) const;
    XYZ station(Point point) const;
    std::vector<float> predict(std::span<const XYZ> sources, std::span<const XYZ> stations) const;
    static std::vector<std::string> available_devices();

private:
    std::string device_;
    mutable Ort::Session session_;
    Json metadata_;
    std::vector<std::string> phases_;
    std::unique_ptr<Projection> projection_;
    std::string station_z_;
};

} // namespace seismicx::detail
