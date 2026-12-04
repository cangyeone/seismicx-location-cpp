#include "uncertainty.hpp"

#include <algorithm>
#include <cmath>

namespace seismicx::detail {
namespace {

using Matrix = std::array<std::array<double, 3>, 3>;

Matrix eigenvectors(Matrix& matrix, int n) {
    Matrix vectors{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    for (int iteration = 0; iteration < 30; ++iteration) {
        int p = 0, q = 1;
        double scale = 0;
        for (int i = 0; i < n; ++i) {
            scale = std::max(scale, std::abs(matrix[i][i]));
            for (int j = i + 1; j < n; ++j) {
                if (std::abs(matrix[i][j]) > std::abs(matrix[p][q])) {
                    p = i;
                    q = j;
                }
            }
        }
        if (std::abs(matrix[p][q]) <= scale * 1e-13) break;
        const double angle = 0.5 * std::atan2(2 * matrix[p][q], matrix[q][q] - matrix[p][p]);
        const double c = std::cos(angle), s = std::sin(angle);
        const double a = matrix[p][p], b = matrix[p][q], d = matrix[q][q];
        matrix[p][p] = c * c * a - 2 * s * c * b + s * s * d;
        matrix[q][q] = s * s * a + 2 * s * c * b + c * c * d;
        matrix[p][q] = matrix[q][p] = 0;
        for (int i = 0; i < n; ++i) {
            if (i != p && i != q) {
                const double x = matrix[i][p], y = matrix[i][q];
                matrix[i][p] = matrix[p][i] = c * x - s * y;
                matrix[i][q] = matrix[q][i] = s * x + c * y;
            }
            const double x = vectors[i][p], y = vectors[i][q];
            vectors[i][p] = c * x - s * y;
            vectors[i][q] = s * x + c * y;
        }
    }
    return vectors;
}

} // namespace

nlohmann::json error_ellipsoid(std::span<const TravelDerivative> rows, int dimensions, bool estimate_origin) {
    const std::size_t fitted = static_cast<std::size_t>(dimensions + estimate_origin);
    if (rows.size() <= fitted) return nullptr;
    Matrix information{}, covariance{};
    std::array<double, 3> sum{};
    double weight = 0, weighted_rss = 0;
    for (const auto& row : rows) {
        weight += row.weight;
        weighted_rss += row.weight * row.residual * row.residual;
        for (int i = 0; i < dimensions; ++i) {
            sum[i] += row.weight * row.gradient[i];
            for (int j = 0; j < dimensions; ++j) {
                information[i][j] += row.weight * row.gradient[i] * row.gradient[j];
            }
        }
    }
    if (!(weight > 0) || !std::isfinite(weighted_rss)) return nullptr;
    if (estimate_origin) {
        // Schur complement removes the jointly fitted origin time.
        for (int i = 0; i < dimensions; ++i) {
            for (int j = 0; j < dimensions; ++j) information[i][j] -= sum[i] * sum[j] / weight;
        }
    }

    const auto vectors = eigenvectors(information, dimensions);
    std::array<int, 3> order{0, 1, 2};
    std::sort(order.begin(), order.begin() + dimensions,
              [&](int a, int b) { return information[a][a] < information[b][b]; });
    const double largest = information[order[dimensions - 1]][order[dimensions - 1]];
    const double smallest = information[order.front()][order.front()];
    if (!std::isfinite(largest) || !(largest > 0) || !(smallest > largest * 1e-8)) return nullptr;

    const double variance_scale = std::max(1.0, weighted_rss / static_cast<double>(rows.size() - fitted));
    constexpr double chi2_95_2d = 5.991464547;
    constexpr double chi2_95_3d = 7.814727903;
    const double shell = dimensions == 3 ? chi2_95_3d : chi2_95_2d;
    auto axes = nlohmann::json::array();
    for (int rank = 0; rank < dimensions; ++rank) {
        const int k = order[rank];
        const double variance = variance_scale / information[k][k];
        if (!std::isfinite(variance * shell)) return nullptr;
        for (int i = 0; i < dimensions; ++i) {
            for (int j = 0; j < dimensions; ++j) covariance[i][j] += variance * vectors[i][k] * vectors[j][k];
        }
        axes.push_back({{"semi_axis_km", std::sqrt(shell * variance)},
                        {"direction_end", {vectors[0][k], vectors[1][k], vectors[2][k]}}});
    }
    return {{"method", "local_weighted_linearization"}, {"confidence_level", 0.95}, {"dimensions", dimensions},
            {"used_picks", rows.size()}, {"axes", std::move(axes)}, {"covariance_end_km2", covariance}};
}

} // namespace seismicx::detail
