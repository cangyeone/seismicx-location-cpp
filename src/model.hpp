#pragma once

#include <array>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>
#include <geodesic.h>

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

    std::array<double, 3> forward(Point point) const;
    Point inverse(double x, double y, double depth) const;

private:
    std::optional<geod_geodesic> geodesic_;
    double lon0_ = 0;
    double lat0_ = 0;
    double scale_ = 1;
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
