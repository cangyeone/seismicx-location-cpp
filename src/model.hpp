#pragma once

#include <array>
#include <filesystem>
#include <memory>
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
using Range = std::array<double, 2>;

Json read_json_file(const std::filesystem::path& path);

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
    struct ProjectedCrs;
    std::shared_ptr<ProjectedCrs> crs_;
    std::optional<geod_geodesic> geodesic_;
    double lon0_ = 0;
    double lat0_ = 0;
    double scale_ = 1;
};

struct Coordinates {
    XYZ input{};
    const char* issue = nullptr;
};

class Model {
public:
    Model(const std::filesystem::path& path, std::string requested);

    const Json& metadata() const { return metadata_; }
    const std::string& device() const { return device_; }
    const std::vector<std::string>& phases() const { return phases_; }

    Coordinates coordinates(Point point, bool source) const;
    const char* distance_issue(Point source, Point station) const;
    Range depth_limits() const { return source_depth_.value_or(Range{0, 70}); }
    double phase_mae(std::size_t index) const { return phase_mae_[index]; }
    std::vector<float> predict(std::span<const XYZ> sources, std::span<const XYZ> stations) const;
    static std::vector<std::string> available_devices();

private:
    std::string device_;
    mutable Ort::Session session_;
    Json metadata_;
    std::vector<std::string> phases_;
    std::unique_ptr<Projection> projection_;
    std::string station_z_;
    std::optional<Range> longitude_, latitude_, source_depth_, station_depth_, distance_;
    std::optional<Range> projected_x_km_, projected_y_km_;
    std::optional<double> projected_xy_limit_km_, earth_radius_km_;
    double projected_units_per_km_ = 1;
    std::vector<double> phase_mae_;
};

} // namespace seismicx::detail
