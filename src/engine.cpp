#include "model.hpp"

#include <seismicx/location.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace seismicx {
namespace {

using detail::Json;
using detail::Model;
using detail::Point;
using detail::Projection;
using detail::XYZ;

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double radians = std::numbers::pi / 180;

double number(const Json& value, std::string_view field) {
    if (!value.is_number()) throw std::invalid_argument(std::string(field) + " must be a number");
    const double result = value.get<double>();
    if (!std::isfinite(result)) throw std::invalid_argument(std::string(field) + " must be finite");
    return result;
}

double optional_number(const Json& value, const char* field, double fallback) {
    return value.contains(field) ? number(value.at(field), field) : fallback;
}

Point point(const Json& value, bool source) {
    const auto lon = number(value.at("longitude"), "longitude");
    const auto lat = number(value.at("latitude"), "latitude");
    if (std::abs(lon) > 180 || std::abs(lat) > 90) throw std::invalid_argument("longitude or latitude is out of range");
    const bool has_depth = value.contains("depth_km");
    const bool has_elevation = value.contains("elevation_m");
    if (source && has_elevation) throw std::invalid_argument("event coordinates require depth_km");
    if (has_depth && has_elevation) throw std::invalid_argument("provide station depth_km or elevation_m");
    const double depth = has_depth || source ? number(value.at("depth_km"), "depth_km") :
                         -optional_number(value, "elevation_m", 0) / 1000;
    if (source && depth < 0) throw std::invalid_argument("event depth_km must be nonnegative");
    return {lon, lat, depth};
}

Json to_json(Point p) {
    return {{"longitude", p.lon}, {"latitude", p.lat}, {"depth_km", p.z_km}};
}

double timestamp(const Json& value) {
    if (value.is_number()) {
        const double epoch = number(value, "timestamp");
        if (epoch < -62167219200.0 || epoch >= 253402300800.0) {
            throw std::invalid_argument("timestamp is outside years 0000–9999; use Unix seconds");
        }
        return epoch;
    }
    if (!value.is_string()) throw std::invalid_argument("timestamp must be Unix seconds or ISO 8601");
    static const std::regex pattern(
        R"(^(\d{4})-(\d{2})-(\d{2})[Tt ](\d{2}):(\d{2}):(\d{2})(\.\d{1,9})?([Zz]|([+-])(\d{2}):?(\d{2}))$)");
    const auto input = value.get<std::string>();
    std::smatch m;
    if (!std::regex_match(input, m, pattern)) throw std::invalid_argument("invalid ISO 8601 timestamp or missing timezone");
    auto part = [&](std::size_t i) { return std::stoi(m[i].str()); };
    using namespace std::chrono;
    const year_month_day day{year{part(1)}, month{static_cast<unsigned>(part(2))}, std::chrono::day{static_cast<unsigned>(part(3))}};
    const int hour = part(4), minute = part(5), second = part(6);
    if (!day.ok() || hour > 23 || minute > 59 || second > 59) throw std::invalid_argument("invalid timestamp date or clock");
    const double fraction = m[7].matched ? std::stoi(m[7].str().substr(1)) / std::pow(10.0, m[7].length() - 1) : 0;
    int offset = 0;
    if (m[9].matched) {
        if (part(10) > 23 || part(11) > 59) throw std::invalid_argument("invalid timestamp UTC offset");
        offset = (part(10) * 60 + part(11)) * (m[9].str() == "-" ? -1 : 1);
    }
    return static_cast<double>(duration_cast<seconds>(sys_days{day}.time_since_epoch()).count()) +
           hour * 3600 + minute * 60 + second + fraction - offset * 60;
}

struct Station {
    std::string id;
    Point position;
    XYZ input;
};

using Stations = std::vector<Station>;

Stations read_stations(const Json& request, const Model& model) {
    const auto& rows = request.at("stations");
    if (!rows.is_array() || rows.empty() || rows.size() > 4096) {
        throw std::invalid_argument("stations must be an array with 1 to 4096 entries");
    }
    Stations stations;
    std::set<std::string> ids;
    for (const auto& row : rows) {
        const auto id = row.at("id").get<std::string>();
        if (id.empty() || !ids.insert(id).second) throw std::invalid_argument("station IDs must be nonempty and unique");
        const auto position = point(row, false);
        stations.push_back({id, position, model.station(position)});
    }
    return stations;
}

struct Pick {
    std::size_t station;
    std::optional<std::string> phase;
    std::vector<std::size_t> choices;
    std::optional<double> time;
    bool relative;
    double sigma;
    Json id;
};

std::vector<std::size_t> phase_choices(const Model& model, const std::optional<std::string>& phase) {
    const auto& phases = model.phases();
    std::vector<std::size_t> result;
    if (!phase) {
        for (const auto& preferred : {"Pg", "Sg", "Pn", "Sn"}) {
            if (const auto p = std::find(phases.begin(), phases.end(), preferred); p != phases.end()) {
                result.push_back(static_cast<std::size_t>(p - phases.begin()));
            }
        }
        for (std::size_t j = 0; j < phases.size(); ++j) {
            if (std::find(result.begin(), result.end(), j) == result.end()) result.push_back(j);
        }
        return result;
    }
    if (const auto p = std::find(phases.begin(), phases.end(), *phase); p != phases.end()) {
        return {static_cast<std::size_t>(p - phases.begin())};
    }
    if (*phase == "P" || *phase == "S") {
        for (std::size_t j = 0; j < phases.size(); ++j) {
            if (phases[j] == *phase + "g" || phases[j] == *phase + "n") result.push_back(j);
        }
    }
    if (result.empty()) throw std::invalid_argument("phase is unsupported by the selected model: " + *phase);
    return result;
}

std::vector<Pick> read_picks(const Json& request, const Stations& stations, const Model& model, bool locating) {
    const auto& rows = request.at("picks");
    if (!rows.is_array() || rows.empty() || rows.size() > (locating ? 512u : 8192u)) {
        throw std::invalid_argument("picks is empty or exceeds the maximum batch size");
    }
    std::unordered_map<std::string, std::size_t> index;
    for (std::size_t i = 0; i < stations.size(); ++i) index.emplace(stations[i].id, i);
    std::vector<Pick> picks;
    for (const auto& row : rows) {
        const auto key = row.at("station_id").get<std::string>();
        if (!index.contains(key)) throw std::invalid_argument("unknown station_id: " + key);
        std::optional<std::string> phase;
        if (row.contains("phase") && !row.at("phase").is_null()) phase = row.at("phase").get<std::string>();
        const bool relative = row.contains("travel_time_s");
        if (relative && row.contains("time")) throw std::invalid_argument("provide pick time or travel_time_s");
        std::optional<double> time;
        if (relative) {
            time = number(row.at("travel_time_s"), "travel_time_s");
            if (*time < 0) throw std::invalid_argument("observed travel_time_s must be nonnegative");
        }
        if (row.contains("time")) time = timestamp(row.at("time"));
        if (locating && !time) throw std::invalid_argument("locate requires time or travel_time_s for each pick");
        const double sigma = optional_number(row, "sigma_s", 0.5);
        if (sigma < 0.001 || sigma > 60) throw std::invalid_argument("sigma_s must be within [0.001, 60]");
        picks.push_back({index.at(key), phase, phase_choices(model, phase), time, relative, sigma,
                         row.contains("id") ? row.at("id") : Json(nullptr)});
    }
    return picks;
}

struct Match {
    std::size_t phase = 0;
    double travel = infinity;
    double residual = infinity;
};

bool valid(float time) { return std::isfinite(time) && time >= 0; }

Match match(const float* travel, const Pick& pick, std::optional<double> observed) {
    Match found;
    double best = infinity;
    const bool earliest = pick.phase.has_value() || !observed;
    for (auto j : pick.choices) {
        if (!valid(travel[j])) continue;
        const double residual = observed ? *observed - travel[j] : 0;
        const double loss = earliest ? travel[j] : std::abs(residual);
        if (loss < best) {
            best = loss;
            found = {j, travel[j], residual};
        }
    }
    return found;
}

Json arrival(const Match& match, const Model& model, std::optional<double> origin, bool residual) {
    if (!std::isfinite(match.travel)) return {{"phase", nullptr}, {"travel_time_s", nullptr}, {"available", false}};
    Json result{{"phase", model.phases()[match.phase]}, {"travel_time_s", match.travel}, {"available", true}};
    if (origin) result["predicted_time"] = *origin + match.travel;
    if (residual) result["residual_s"] = match.residual;
    return result;
}

Json predict(const Json& request, const Stations& stations, const Model& model) {
    const auto& event = request.at("event");
    const auto source = model.source(point(event, true));
    std::optional<double> origin;
    if (event.contains("origin_time")) origin = timestamp(event.at("origin_time"));
    std::vector<XYZ> sources(stations.size(), source), receivers;
    for (const auto& station : stations) receivers.push_back(station.input);
    const auto values = model.predict(sources, receivers);
    const auto nphase = model.phases().size();
    Json rows = Json::array();
    if (request.contains("picks")) {
        if (request.contains("phases")) throw std::invalid_argument("provide picks or phases");
        for (const auto& pick : read_picks(request, stations, model, false)) {
            auto obs = pick.time;
            if (obs && !pick.relative) {
                if (!origin) throw std::invalid_argument("timestamped prediction picks require event origin_time");
                *obs -= *origin;
            }
            auto row = arrival(match(values.data() + pick.station * nphase, pick, obs), model, origin, obs.has_value());
            row["station_id"] = stations[pick.station].id;
            if (pick.phase) row["requested_phase"] = *pick.phase;
            if (!pick.id.is_null()) row["id"] = pick.id;
            rows.push_back(std::move(row));
        }
    } else {
        const auto phases = request.value("phases", model.phases());
        if (phases.empty()) throw std::invalid_argument("phases must contain at least one phase");
        std::vector<Pick> phase_picks;
        for (const auto& phase : phases) phase_picks.push_back({0, phase, phase_choices(model, phase), {}, false, 0.5, nullptr});
        for (std::size_t i = 0; i < stations.size(); ++i) {
            for (const auto& pick : phase_picks) {
                auto row = arrival(match(values.data() + i * nphase, pick, {}), model, origin, false);
                row["requested_phase"] = *pick.phase;
                row["station_id"] = stations[i].id;
                rows.push_back(std::move(row));
            }
        }
    }
    return {{"arrivals", std::move(rows)}};
}

struct Candidate {
    double x;
    double y;
    double z;
    double score = infinity;
    double origin = 0;
    std::size_t available = 0;
};

double loss(double standard) {
    const double r = std::abs(standard);
    return r <= 1.5 ? r * r / 2 : 1.5 * (r - 0.75);
}

double fit_origin(const float* times, const std::vector<Pick>& picks, std::size_t width, double origin) {
    for (int step = 0; step < 15; ++step) {
        double shift = 0, total_weight = 0;
        for (const auto& pick : picks) {
            const auto ray = match(times + pick.station * width, pick, *pick.time - origin);
            if (!std::isfinite(ray.travel)) continue;
            const double weight = std::min(1.0, 1.5 * pick.sigma / std::max(std::abs(ray.residual), 1e-12)) /
                                  (pick.sigma * pick.sigma);
            shift += weight * ray.residual;
            total_weight += weight;
        }
        if (total_weight == 0 || std::abs(shift / total_weight) < 1e-4) break;
        origin += shift / total_weight;
    }
    return origin;
}

void score_candidate(Candidate& candidate, const float* times, const std::vector<Pick>& picks,
                     std::size_t width, std::optional<double> fixed_origin, bool ambiguous) {
    std::vector<double> starts;
    if (fixed_origin) {
        starts.push_back(*fixed_origin);
    } else {
        std::vector<double> offsets;
        std::vector<double> extra;
        for (const auto& pick : picks) {
            const float* row = times + pick.station * width;
            const auto earliest = match(row, pick, {});
            if (!std::isfinite(earliest.travel)) continue;
            offsets.push_back(*pick.time - earliest.travel);
            if (ambiguous && !pick.phase && extra.size() < 18) {
                for (const auto j : pick.choices) {
                    if (valid(row[j])) extra.push_back(*pick.time - row[j]);
                }
            }
        }
        if (offsets.empty()) return;
        std::sort(offsets.begin(), offsets.end());
        starts.push_back(offsets[offsets.size() / 2]);
        if (ambiguous) {
            starts.push_back(offsets[offsets.size() / 4]);
            starts.push_back(offsets[offsets.size() * 3 / 4]);
            std::sort(extra.begin(), extra.end());
            for (std::size_t j = 0; j < extra.size(); j += std::max<std::size_t>(1, extra.size() / 5)) {
                if (std::abs(extra[j] - starts.back()) > 0.1) starts.push_back(extra[j]);
            }
        }
    }
    for (double origin : starts) {
        if (!fixed_origin) origin = fit_origin(times, picks, width, origin);
        double score = 0;
        std::set<std::size_t> present;
        std::size_t available = 0;
        for (const auto& pick : picks) {
            const auto ray = match(times + pick.station * width, pick, *pick.time - origin);
            if (std::isfinite(ray.travel)) {
                score += loss(ray.residual / pick.sigma);
                present.insert(pick.station);
                ++available;
            } else {
                score += loss(10);
            }
        }
        if (present.size() >= 4 && score < candidate.score) {
            candidate.score = score;
            candidate.origin = origin;
            candidate.available = available;
        }
    }
}

Point network_center(const Stations& stations, const std::set<std::size_t>& used) {
    std::array<double, 3> sum{};
    for (const auto i : used) {
        const auto p = stations[i].position;
        const double lat = p.lat * radians, lon = p.lon * radians;
        sum[0] += std::cos(lat) * std::cos(lon);
        sum[1] += std::cos(lat) * std::sin(lon);
        sum[2] += std::sin(lat);
    }
    const double h = std::hypot(sum[0], sum[1]);
    if (std::hypot(h, sum[2]) < 1e-6) throw std::invalid_argument("cannot infer search center from station network");
    return {std::atan2(sum[1], sum[0]) / radians, std::atan2(sum[2], h) / radians, 0};
}

std::vector<float> evaluate_batch(std::span<const Candidate> candidates, const Projection& search,
                                  const Stations& stations, const Model& model) {
    std::vector<XYZ> sources, receivers;
    sources.reserve(candidates.size() * stations.size());
    receivers.reserve(sources.capacity());
    for (const auto& candidate : candidates) {
        const auto source = model.source(search.inverse(candidate.x, candidate.y, candidate.z));
        for (const auto& station : stations) {
            sources.push_back(source);
            receivers.push_back(station.input);
        }
    }
    return model.predict(sources, receivers);
}

Json locate(const Json& request, const Stations& all_stations, const Model& model) {
    auto picks = read_picks(request, all_stations, model, true);
    std::set<std::size_t> used;
    bool unknown_phase = false;
    const bool relative = picks.front().relative;
    double time_base = relative ? 0 : *picks.front().time;
    for (const auto& p : picks) {
        if (p.relative != relative) throw std::invalid_argument("all locate picks must use the same time representation");
        used.insert(p.station);
        unknown_phase |= !p.phase.has_value();
        if (!relative) time_base = std::min(time_base, *p.time);
    }
    if (used.size() < 4) throw std::invalid_argument("locate requires picks at four or more distinct stations");
    Stations stations;
    std::vector<std::size_t> station_map(all_stations.size());
    std::set<std::pair<double, double>> station_locations;
    for (auto i : used) {
        station_map[i] = stations.size();
        stations.push_back(all_stations[i]);
        const auto& p = all_stations[i].position;
        station_locations.emplace(p.lat, std::abs(p.lat) == 90 ? 0 : (p.lon == 180 ? -180 : p.lon));
    }
    if (station_locations.size() < 4) throw std::invalid_argument("locate requires four or more distinct station locations");
    for (auto& pick : picks) {
        *pick.time -= time_base;
        pick.station = station_map[pick.station];
    }

    const Json config = request.value("search", Json::object());
    if (!config.is_object()) throw std::invalid_argument("search must be an object");
    const Json event = request.value("event", Json::object());
    if (!event.is_object()) throw std::invalid_argument("event must be an object");
    auto location = [](Json record) {
        if (!record.contains("depth_km")) record["depth_km"] = 0;
        return point(record, true);
    };
    std::optional<Point> initial;
    if (event.contains("longitude") || event.contains("latitude")) initial = location(event);
    Point center;
    if (config.contains("center")) center = location(config.at("center"));
    else if (initial) center = *initial;
    else center = network_center(all_stations, used);
    Projection search({{"type", "aeqd"}, {"units", "km"}, {"lon0", center.lon}, {"lat0", center.lat}});
    double extent = 0;
    for (const auto& station : stations) {
        auto xy = search.forward(station.position);
        extent = std::max(extent, std::hypot(xy[0], xy[1]));
    }
    const double radius = optional_number(config, "radius_km", std::clamp(extent * 1.25, 25.0, 250.0));
    const auto limits = model.metadata().value("source_depth_km", std::array<double, 2>{0, 70});
    const double min_z = optional_number(config, "min_depth_km", limits[0]);
    const double max_z = optional_number(config, "max_depth_km", limits[1]);
    if (radius <= 0 || radius > 1000 || min_z < limits[0] || max_z > limits[1] || min_z > max_z) {
        throw std::invalid_argument("invalid search radius or depth bounds for the selected model");
    }
    std::optional<double> fixed_origin;
    if (relative) fixed_origin = 0;
    if (event.contains("origin_time")) {
        if (relative) throw std::invalid_argument("omit origin_time when locate picks use travel_time_s");
        fixed_origin = timestamp(event.at("origin_time")) - time_base;
    }

    std::vector<Candidate> candidates;
    for (int i = -4; i <= 4; ++i) {
        for (int j = -4; j <= 4; ++j) {
            if (i * i + j * j > 16) continue;
            for (int k = 0; k <= (min_z == max_z ? 0 : 6); ++k) {
                candidates.push_back({i * radius / 4, j * radius / 4, min_z + k * (max_z - min_z) / 6});
            }
        }
    }
    if (initial && event.contains("depth_km")) {
        const auto start = search.forward(*initial);
        if (std::hypot(start[0], start[1]) <= radius && start[2] >= min_z && start[2] <= max_z) {
            candidates.push_back({start[0], start[1], start[2]});
        }
    }
    Candidate best{};
    double xy_step = radius / 4, z_step = (max_z - min_z) / 6;
    const std::size_t width = model.phases().size();
    const std::size_t stride = stations.size() * width;
    std::vector<Candidate> seeds;
    for (int round = 0; round < 12; ++round) {
        for (std::size_t begin = 0; begin < candidates.size(); begin += 48) {
            std::span<Candidate> batch(candidates.data() + begin, std::min<std::size_t>(48, candidates.size() - begin));
            const auto times = evaluate_batch(batch, search, stations, model);
            for (std::size_t i = 0; i < batch.size(); ++i) {
                score_candidate(batch[i], times.data() + i * stride, picks, width, fixed_origin, unknown_phase);
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) { return a.score < b.score; });
        if (candidates.empty() || !std::isfinite(candidates.front().score)) break;
        if (candidates.front().score <= best.score) best = candidates.front();
        seeds.clear();
        for (const auto& c : candidates) {
            if (!std::isfinite(c.score)) break;
            const auto too_close = [&](const Candidate& other) {
                return std::hypot(c.x - other.x, c.y - other.y) < xy_step * 0.9 &&
                       std::abs(c.z - other.z) < std::max(0.001, z_step * 0.9);
            };
            if (std::none_of(seeds.begin(), seeds.end(), too_close)) seeds.push_back(c);
            if (seeds.size() == 7) break;
        }
        xy_step *= 0.55;
        z_step *= 0.65;
        candidates.clear();
        std::set<std::array<double, 3>> coordinates;
        for (const auto& seed : seeds) {
            for (int i = -1; i <= 1; ++i) for (int j = -1; j <= 1; ++j) for (int k = -1; k <= 1; ++k) {
                double x = seed.x + i * xy_step;
                double y = seed.y + j * xy_step;
                const double planar = std::hypot(x, y);
                if (planar > radius) {
                    x *= radius / planar;
                    y *= radius / planar;
                }
                const double z = std::clamp(seed.z + k * z_step, min_z, max_z);
                if (coordinates.insert({x, y, z}).second) candidates.push_back({x, y, z});
            }
        }
    }
    if (!std::isfinite(best.score)) throw std::runtime_error("no location in the search domain has four stations with supported arrivals");
    const auto times = evaluate_batch(std::span(&best, 1), search, stations, model);
    Json residuals = Json::array();
    double squared = 0;
    for (const auto& pick : picks) {
        const auto ray = match(times.data() + pick.station * width, pick, *pick.time - best.origin);
        auto row = arrival(ray, model, relative ? std::nullopt : std::optional(time_base + best.origin), true);
        row["station_id"] = stations[pick.station].id;
        if (pick.phase) row["requested_phase"] = *pick.phase;
        if (!pick.id.is_null()) row["id"] = pick.id;
        if (std::isfinite(ray.travel)) squared += ray.residual * ray.residual;
        residuals.push_back(std::move(row));
    }
    Json result{{"event", to_json(search.inverse(best.x, best.y, best.z))},
                {"arrivals", std::move(residuals)}, {"rms_s", std::sqrt(squared / static_cast<double>(best.available))},
                {"used_picks", best.available}, {"total_picks", picks.size()},
                {"objective", best.score}};
    if (!relative) result["event"]["origin_time"] = time_base + best.origin;
    return result;
}

} // namespace

struct Locator::Impl {
    Model model;
    explicit Impl(const std::filesystem::path& path, const std::string& device) : model(path, device) {}
};

Locator::Locator(const std::filesystem::path& model, std::string device)
    : impl_(std::make_unique<Impl>(model, device)) {}
Locator::~Locator() = default;
Locator::Locator(Locator&&) noexcept = default;
Locator& Locator::operator=(Locator&&) noexcept = default;

std::vector<std::string> Locator::available_devices() { return Model::available_devices(); }

Json Locator::metadata() const {
    auto result = impl_->model.metadata();
    result["device"] = impl_->model.device();
    return result;
}

Json Locator::run(const Json& request) const {
    const auto operation = request.value("operation", std::string("predict"));
    if (operation == "info") return metadata();
    if (operation != "predict" && operation != "locate") throw std::invalid_argument("operation must be info, predict, or locate");
    const auto stations = read_stations(request, impl_->model);
    auto response = operation == "predict" ? predict(request, stations, impl_->model) : locate(request, stations, impl_->model);
    response["operation"] = operation;
    response["model"] = impl_->model.metadata().at("name");
    response["device"] = impl_->model.device();
    return response;
}

std::string Locator::run_json(std::string_view request) const {
    return run(Json::parse(request)).dump();
}

} // namespace seismicx
