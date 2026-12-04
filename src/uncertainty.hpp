#pragma once

#include <array>
#include <span>

#include <nlohmann/json.hpp>

namespace seismicx::detail {

struct TravelDerivative {
    std::array<double, 3> gradient;
    double residual;
    double weight;
};

nlohmann::json error_ellipsoid(std::span<const TravelDerivative> rows, int dimensions, bool estimate_origin);

} // namespace seismicx::detail
