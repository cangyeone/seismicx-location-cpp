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
constexpr double huber_threshold = 1.5;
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

std::vector<std::size_t> phase_choices(const Model& model, const std::optional<std::string>& phase,
                                       bool allow_unavailable = false) {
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
    if (result.empty() && !allow_unavailable) {
        throw std::invalid_argument("phase is unsupported by the selected model: " + *phase);
    }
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
        picks.push_back({index.at(key), phase, phase_choices(model, phase, locating), time, relative, sigma,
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

Json arrival(const Match& match, const Model& model, std::optional<double> origin,
             std::optional<double> observed) {
    const bool available = std::isfinite(match.travel);
    Json result{{"phase", available ? Json(model.phases()[match.phase]) : Json(nullptr)},
                {"travel_time_s", available ? Json(match.travel) : Json(nullptr)},
                {"available", available}};
    if (available && origin) result["predicted_time"] = *origin + match.travel;
    if (observed) {
        result["observed_travel_time_s"] = *observed;
        result["residual_s"] = available ? Json(match.residual) : Json(nullptr);
        result["absolute_error_s"] = available ? Json(std::abs(match.residual)) : Json(nullptr);
    }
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
            auto row = arrival(match(values.data() + pick.station * nphase, pick, obs), model, origin, obs);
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
                auto row = arrival(match(values.data() + i * nphase, pick, {}), model, origin, {});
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
    return r <= huber_threshold ? r * r / 2 : huber_threshold * (r - huber_threshold / 2);
}

double fit_origin(const float* times, const std::vector<Pick>& picks, std::size_t width, double origin) {
    for (int step = 0; step < 15; ++step) {
        double shift = 0, total_weight = 0;
        for (const auto& pick : picks) {
            const auto ray = match(times + pick.station * width, pick, *pick.time - origin);
            if (!std::isfinite(ray.travel)) continue;
            const double weight = std::min(1.0, huber_threshold * pick.sigma / std::max(std::abs(ray.residual), 1e-12)) /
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

struct LocationSearch {
    std::vector<Pick> picks;
    Stations stations;
    Projection projection;
    std::vector<Candidate> candidates;
    std::optional<double> fixed_origin;
    double radius;
    double min_z;
    double max_z;
    double time_base;
    double xy_step;
    double z_step;
    bool relative;
    bool unknown_phase;
    Candidate best{};
    std::vector<float> best_times{};

    void score(Candidate& candidate, std::span<const float> times, std::size_t width);
    void refine();
    Json result(const Model& model) const;
};

void LocationSearch::score(Candidate& candidate, std::span<const float> times, std::size_t width) {
    score_candidate(candidate, times.data(), picks, width, fixed_origin, unknown_phase);
    if (candidate.score < best.score) {
        best = candidate;
        best_times.assign(times.begin(), times.end());
    }
}

void LocationSearch::refine() {
    std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) { return a.score < b.score; });
    if (candidates.empty() || !std::isfinite(candidates.front().score)) {
        candidates.clear();
        return;
    }
    std::vector<Candidate> seeds;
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

Json LocationSearch::result(const Model& model) const {
    if (best_times.empty()) {
        throw std::runtime_error("no location in the search domain has four stations with supported arrivals");
    }
    struct StationErrors {
        std::size_t used = 0;
        std::size_t excluded = 0;
        double squared = 0;
    };
    const auto width = model.phases().size();
    const auto origin = relative ? std::nullopt : std::optional(time_base + best.origin);
    std::vector<StationErrors> errors(stations.size());
    Json residuals = Json::array();
    double squared = 0;
    for (const auto& pick : picks) {
        const double observed = *pick.time - best.origin;
        const auto ray = match(best_times.data() + pick.station * width, pick, observed);
        auto row = arrival(ray, model, origin, observed);
        row["station_id"] = stations[pick.station].id;
        if (pick.phase) row["requested_phase"] = *pick.phase;
        if (!pick.id.is_null()) row["id"] = pick.id;
        auto& stats = errors[pick.station];
        const bool excluded = !std::isfinite(ray.travel);
        row["excluded"] = excluded;
        row["downweighted"] = !excluded && std::abs(ray.residual) > huber_threshold * pick.sigma;
        if (excluded) {
            row["exclusion_reason"] = pick.choices.empty() ? "unsupported_phase" : "unavailable_travel_time";
            ++stats.excluded;
        } else {
            const double error_squared = ray.residual * ray.residual;
            stats.squared += error_squared;
            squared += error_squared;
            ++stats.used;
        }
        residuals.push_back(std::move(row));
    }
    Json station_errors = Json::array();
    for (std::size_t i = 0; i < stations.size(); ++i) {
        const auto& stats = errors[i];
        Json rms = stats.used ? Json(std::sqrt(stats.squared / static_cast<double>(stats.used))) : Json(nullptr);
        station_errors.push_back({{"station_id", stations[i].id}, {"rms_s", std::move(rms)},
                                  {"used_picks", stats.used}, {"excluded_picks", stats.excluded}});
    }
    Json result{{"event", to_json(projection.inverse(best.x, best.y, best.z))},
                {"arrivals", std::move(residuals)}, {"station_errors", std::move(station_errors)},
                {"rms_s", std::sqrt(squared / static_cast<double>(best.available))},
                {"used_picks", best.available}, {"total_picks", picks.size()},
                {"objective", best.score}};
    if (origin) result["event"]["origin_time"] = *origin;
    return result;
}

LocationSearch prepare_search(const Json& request, const Stations& all_stations, const Model& model) {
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
    return {std::move(picks), std::move(stations), std::move(search), std::move(candidates),
            fixed_origin, radius, min_z, max_z, time_base, radius / 4, (max_z - min_z) / 6,
            relative, unknown_phase};
}

struct InferenceStats {
    std::size_t runs = 0;
    std::size_t mixed_event_runs = 0;
    std::size_t max_rows = 0;
};

InferenceStats run_searches(std::span<LocationSearch* const> searches, const Model& model) {
    constexpr std::size_t max_rows = 24576;
    constexpr int search_rounds = 12;
    const auto width = model.phases().size();
    struct Work {
        LocationSearch* search;
        Candidate* candidate;
        std::size_t first_row;
    };
    std::vector<Work> work;
    std::vector<XYZ> sources, receivers;
    InferenceStats stats;
    bool mixed = false;
    auto flush = [&] {
        if (work.empty()) return;
        const auto times = model.predict(sources, receivers);
        ++stats.runs;
        stats.mixed_event_runs += mixed;
        stats.max_rows = std::max(stats.max_rows, sources.size());
        for (const auto& entry : work) {
            const auto offset = entry.first_row * width;
            const auto size = entry.search->stations.size() * width;
            entry.search->score(*entry.candidate, std::span(times).subspan(offset, size), width);
        }
        work.clear();
        sources.clear();
        receivers.clear();
        mixed = false;
    };

    for (int round = 0; round < search_rounds; ++round) {
        std::size_t count = 0;
        for (auto* search : searches) count = std::max(count, search->candidates.size());
        if (count == 0) break;
        // Round-robin over events so even a partially filled tensor mixes event hypotheses.
        for (std::size_t i = 0; i < count; ++i) {
            for (auto* search : searches) {
                if (i >= search->candidates.size()) continue;
                if (sources.size() + search->stations.size() > max_rows) flush();
                mixed |= !work.empty() && work.front().search != search;
                auto& candidate = search->candidates[i];
                work.push_back({search, &candidate, sources.size()});
                const auto source = model.source(search->projection.inverse(candidate.x, candidate.y, candidate.z));
                for (const auto& station : search->stations) {
                    sources.push_back(source);
                    receivers.push_back(station.input);
                }
            }
        }
        flush();
        if (round + 1 < search_rounds) {
            for (auto* search : searches) search->refine();
        }
    }
    return stats;
}

Json locate(const Json& request, const Stations& stations, const Model& model) {
    auto search = prepare_search(request, stations, model);
    const std::array searches{&search};
    run_searches(searches, model);
    return search.result(model);
}

Json locate_batch(const Json& request, const Model& model) {
    const auto& events = request.at("events");
    if (!events.is_array() || events.empty() || events.size() > 128) {
        throw std::invalid_argument("events must be an array with 1 to 128 entries");
    }
    const auto common_stations = request.contains("stations") ? read_stations(request, model) : Stations{};
    struct BatchEvent {
        Json id;
        std::optional<LocationSearch> search;
        Json result;
    };
    std::vector<BatchEvent> entries;
    entries.reserve(events.size());
    std::vector<LocationSearch*> searches;
    searches.reserve(events.size());
    for (const auto& event : events) {
        auto& entry = entries.emplace_back();
        try {
            if (!event.is_object()) throw std::invalid_argument("each batch event must be an object");
            if (event.contains("id")) entry.id = event.at("id");
            if (event.contains("stations")) {
                entry.search = prepare_search(event, read_stations(event, model), model);
            } else {
                if (common_stations.empty()) throw std::invalid_argument("provide batch or event stations");
                entry.search = prepare_search(event, common_stations, model);
            }
            searches.push_back(&*entry.search);
        } catch (const std::exception& error) {
            entry.result = {{"error", error.what()}};
        }
    }
    const auto stats = run_searches(searches, model);
    Json results = Json::array();
    for (auto& entry : entries) {
        if (entry.search) {
            try {
                entry.result = entry.search->result(model);
            } catch (const std::exception& error) {
                entry.result = {{"error", error.what()}};
            }
        }
        if (!entry.id.is_null()) entry.result["id"] = std::move(entry.id);
        results.push_back(std::move(entry.result));
    }
    return {{"events", std::move(results)},
            {"inference", {{"runs", stats.runs}, {"mixed_event_runs", stats.mixed_event_runs},
                           {"max_rows", stats.max_rows}}}};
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
    const auto& model = impl_->model;
    Json response;
    if (operation == "locate_batch") {
        response = locate_batch(request, model);
    } else if (operation == "predict" || operation == "locate") {
        const auto stations = read_stations(request, model);
        response = operation == "predict" ? predict(request, stations, model) : locate(request, stations, model);
    } else {
        throw std::invalid_argument("operation must be info, predict, locate, or locate_batch");
    }
    response["operation"] = operation;
    response["model"] = model.metadata().at("name");
    response["device"] = model.device();
    return response;
}

std::string Locator::run_json(std::string_view request) const {
    return run(Json::parse(request)).dump();
}

} // namespace seismicx
