#include "model.hpp"
#include "uncertainty.hpp"

#include <seismicx/location.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace seismicx {
namespace {

using detail::Coordinates;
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

struct SearchOptions {
    std::optional<double> horizontal_step_km;
    std::optional<double> depth_step_km;
    std::optional<double> fixed_depth_km;
    Json search = Json::object();
    Json event_search = Json::object();
    bool use_z = true;
    bool use_model_error = true;
    bool use_outlier_z = false;
    double outlier_prior = 0.10;
    double outlier_threshold = 0.90;
    double outlier_scale_p_s = 15;
    double outlier_scale_s_s = 20;
    int rounds = 12;
    int max_starts = 7;

    static void validate_search(const Json& value) {
        if (!value.is_object()) throw std::invalid_argument("locator search must be a JSON object");
        for (auto field = value.begin(); field != value.end(); ++field) {
            const auto& key = field.key();
            if (key == "center") {
                if (!field->is_object() || !field->contains("longitude") || !field->contains("latitude")) {
                    throw std::invalid_argument("search.center requires longitude and latitude");
                }
            } else if (key == "radius_km" || key == "min_depth_km" || key == "max_depth_km") {
                number(*field, key);
            } else {
                throw std::invalid_argument("unknown locator search field: " + key);
            }
        }
    }

    Json search_for(const Json& request) const {
        if (request.contains("search")) {
            throw std::invalid_argument("move search from the pick JSON to --locator-config");
        }
        auto result = search;
        if (request.contains("id")) {
            const auto& id = request.at("id");
            const auto key = id.is_string() ? id.get<std::string>() : id.dump();
            if (event_search.contains(key)) result.update(event_search.at(key));
        }
        return result;
    }

    static SearchOptions load(const std::filesystem::path& path) {
        SearchOptions result;
        if (path.empty()) return result;
        std::ifstream stream(path);
        if (!stream) throw std::runtime_error("cannot open locator JSON file: " + path.string());
        const auto config = (stream >> std::ws).eof() ? Json::object() : Json::parse(stream);
        if (!config.is_object()) throw std::invalid_argument("locator JSON must be an object");
        for (auto item = config.begin(); item != config.end(); ++item) {
            const auto& key = item.key();
            if (key == "use_z" || key == "use_model_error" || key == "use_outlier_z") {
                if (!item->is_boolean()) throw std::invalid_argument(key + " must be a boolean");
                if (key == "use_z") result.use_z = item->get<bool>();
                else if (key == "use_model_error") result.use_model_error = item->get<bool>();
                else result.use_outlier_z = item->get<bool>();
            } else if (key == "rounds" || key == "max_starts") {
                const auto count = number(*item, key);
                if (!item->is_number_integer() || count < 1 || count > 64) {
                    throw std::invalid_argument(key + " must be an integer within [1, 64]");
                }
                (key == "rounds" ? result.rounds : result.max_starts) = static_cast<int>(count);
            } else if (key == "horizontal_step_km" || key == "depth_step_km" || key == "fixed_depth_km") {
                if (item->is_null()) continue;
                const auto km = number(*item, key);
                if (km < 0 || (km == 0 && key != "fixed_depth_km")) {
                    throw std::invalid_argument(key + " has an invalid distance");
                }
                if (key == "horizontal_step_km") result.horizontal_step_km = km;
                else if (key == "depth_step_km") result.depth_step_km = km;
                else result.fixed_depth_km = km;
            } else if (key == "outlier_prior" || key == "outlier_threshold") {
                const double value = number(*item, key);
                if (value <= 0 || value >= 1) throw std::invalid_argument(key + " must lie strictly between 0 and 1");
                (key == "outlier_prior" ? result.outlier_prior : result.outlier_threshold) = value;
            } else if (key == "outlier_scale_p_s" || key == "outlier_scale_s_s") {
                const double value = number(*item, key);
                if (value <= 0) throw std::invalid_argument(key + " must be positive");
                (key == "outlier_scale_p_s" ? result.outlier_scale_p_s : result.outlier_scale_s_s) = value;
            } else if (key == "search") {
                validate_search(*item);
                result.search = *item;
            } else if (key == "event_search") {
                if (!item->is_object()) throw std::invalid_argument("event_search must map event IDs to search settings");
                for (const auto& event : *item) validate_search(event);
                result.event_search = *item;
            } else {
                throw std::invalid_argument("unknown locator JSON field: " + key);
            }
        }
        if (result.use_z && result.fixed_depth_km) {
            throw std::invalid_argument("fixed_depth_km in locator JSON requires use_z=false");
        }
        return result;
    }

    Json metadata() const {
        auto distance = [](const auto& value) { return value ? Json(*value) : Json(nullptr); };
        return {{"horizontal_step_km", distance(horizontal_step_km)}, {"depth_step_km", distance(depth_step_km)},
                {"fixed_depth_km", distance(fixed_depth_km)}, {"use_z", use_z}, {"use_model_error", use_model_error},
                {"rounds", rounds}, {"max_starts", max_starts}, {"use_outlier_z", use_outlier_z},
                {"outlier_prior", outlier_prior}, {"outlier_threshold", outlier_threshold},
                {"outlier_scale_p_s", outlier_scale_p_s}, {"outlier_scale_s_s", outlier_scale_s_s},
                {"search", search}, {"event_search", event_search}};
    }
};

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
        double epoch = number(value, "timestamp");
        // Contemporary Unix milliseconds use 13 digits and fall outside the seconds range.
        if (std::abs(epoch) >= 1e12 && std::abs(epoch) < 1e13) epoch /= 1000;
        if (epoch < -62167219200.0 || epoch >= 253402300800.0) {
            throw std::invalid_argument("timestamp is outside years 0000–9999; use Unix seconds or ISO 8601");
        }
        return epoch;
    }
    if (!value.is_string()) throw std::invalid_argument("timestamp must be Unix seconds or ISO 8601");
    static const std::regex pattern(
        R"(^(\d{4})-(\d{2})-(\d{2})[Tt ](\d{2}):(\d{2}):(\d{2})(\.\d{1,9})?([Zz]|([+-])(\d{2}):?(\d{2}))$)");
    const auto input = value.get<std::string>();
    const auto numeric = Json::parse(input, nullptr, false);
    if (numeric.is_number()) return timestamp(numeric);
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
    Coordinates projected;
    std::size_t location_index = 0;
    bool has_supported_pick = false;
};

using Stations = std::vector<Station>;

struct StationCatalog {
    Stations stations;
    std::unordered_map<std::string, std::size_t> index;

    void add(const Json& row, const Model& model) {
        const auto id = row.at("id").get<std::string>();
        if (id.empty()) throw std::invalid_argument("station ID must be nonempty");
        const auto position = point(row, false);
        if (!index.emplace(id, stations.size()).second) {
            throw std::invalid_argument("duplicate station ID: " + id);
        }
        stations.push_back({id, position, model.coordinates(position, false)});
    }
};

StationCatalog read_stations(const Json& request, const Model& model) {
    const auto& rows = request.at("stations");
    if (!rows.is_array() || rows.empty() || rows.size() > 4096) {
        throw std::invalid_argument("stations must be an array with 1 to 4096 entries");
    }
    StationCatalog catalog;
    for (const auto& row : rows) catalog.add(row, model);
    return catalog;
}

const char* pair_issue(Point source, const Station& station, const Model& model) {
    return station.projected.issue ? station.projected.issue : model.distance_issue(source, station.position);
}

void warn_station(Json& warnings, const Station& station, const char* issue) {
    warnings.push_back({{"code", issue}, {"scope", "station"}, {"station_id", station.id}});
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

std::vector<Pick> read_picks(const Json& request, const StationCatalog& catalog,
                             const Model& model, bool locating) {
    const auto& rows = request.at("picks");
    if (!rows.is_array() || rows.empty() || rows.size() > (locating ? 512u : 8192u)) {
        throw std::invalid_argument("picks is empty or exceeds the maximum batch size");
    }
    std::vector<Pick> picks;
    for (const auto& row : rows) {
        const auto key = row.at("station_id").get<std::string>();
        const auto station = catalog.index.find(key);
        if (station == catalog.index.end()) throw std::invalid_argument("unknown station_id: " + key);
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
        picks.push_back({station->second, phase, phase_choices(model, phase, locating), time, relative, sigma,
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

Json predict(const Json& request, const StationCatalog& catalog, const Model& model) {
    const auto& stations = catalog.stations;
    const auto& event = request.at("event");
    const auto position = point(event, true);
    const auto source = model.coordinates(position, true);
    std::optional<double> origin;
    if (event.contains("origin_time")) origin = timestamp(event.at("origin_time"));
    Json warnings = Json::array();
    if (source.issue) warnings.push_back({{"code", source.issue}, {"scope", "source"}});
    std::vector<XYZ> sources, receivers;
    std::vector<std::size_t> indices;
    std::vector<const char*> issues(stations.size(), source.issue);
    if (!source.issue) {
        for (std::size_t i = 0; i < stations.size(); ++i) {
            const auto& station = stations[i];
            issues[i] = pair_issue(position, station, model);
            if (issues[i]) warn_station(warnings, station, issues[i]);
            else {
                indices.push_back(i);
                sources.push_back(source.input);
                receivers.push_back(station.projected.input);
            }
        }
    }
    const auto nphase = model.phases().size();
    const auto predictions = model.predict(sources, receivers);
    std::vector<float> values(stations.size() * nphase, -1.f);
    for (std::size_t i = 0; i < indices.size(); ++i) {
        std::copy_n(predictions.data() + i * nphase, nphase, values.data() + indices[i] * nphase);
    }
    Json rows = Json::array();
    if (request.contains("picks")) {
        if (request.contains("phases")) throw std::invalid_argument("provide picks or phases");
        for (const auto& pick : read_picks(request, catalog, model, false)) {
            auto obs = pick.time;
            if (obs && !pick.relative) {
                if (!origin) throw std::invalid_argument("timestamped prediction picks require event origin_time");
                *obs -= *origin;
            }
            auto row = arrival(match(values.data() + pick.station * nphase, pick, obs), model, origin, obs);
            row["station_id"] = stations[pick.station].id;
            if (issues[pick.station]) row["unavailable_reason"] = issues[pick.station];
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
                if (issues[i]) row["unavailable_reason"] = issues[i];
                rows.push_back(std::move(row));
            }
        }
    }
    return {{"arrivals", std::move(rows)}, {"warnings", std::move(warnings)}};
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

double effective_sigma(const Pick& pick, const Match& ray, const Model* error_model) {
    return error_model ? std::hypot(pick.sigma, error_model->phase_mae(ray.phase)) : pick.sigma;
}

double huber_weight(double residual, double sigma) {
    return std::min(1.0, huber_threshold * sigma / std::max(std::abs(residual), 1e-12)) / (sigma * sigma);
}

double outlier_probability(const Match& ray, const Pick& pick, const Model& model, const SearchOptions& options) {
    const double sigma = effective_sigma(pick, ray, options.use_model_error ? &model : nullptr);
    const auto& phase = model.phases()[ray.phase];
    const double bad_scale = phase.starts_with("S") || phase.starts_with("s") ?
                             options.outlier_scale_s_s : options.outlier_scale_p_s;
    constexpr double nu = 4;
    constexpr double log_student_norm = -0.9808292530117262; // log(3/8) for Student t with four degrees of freedom.
    constexpr double log_normal_norm = 0.9189385332046727;
    const double scaled_good = ray.residual / sigma;
    const double scaled_bad = ray.residual / bad_scale;
    const double good = std::log1p(-options.outlier_prior) + log_student_norm - std::log(sigma)
                        - ((nu + 1) / 2) * std::log1p(scaled_good * scaled_good / nu);
    const double bad = std::log(options.outlier_prior) - log_normal_norm - std::log(bad_scale)
                       - 0.5 * scaled_bad * scaled_bad;
    const double log_ratio = bad - good;
    if (log_ratio >= 0) return 1 / (1 + std::exp(-log_ratio));
    const double ratio = std::exp(log_ratio);
    return ratio / (1 + ratio);
}

double fit_origin(const float* times, const std::vector<Pick>& picks, std::size_t width, double origin,
                  const Model* error_model, std::span<const unsigned char> excluded) {
    for (int step = 0; step < 15; ++step) {
        double shift = 0, total_weight = 0;
        for (std::size_t i = 0; i < picks.size(); ++i) {
            if (!excluded.empty() && excluded[i]) continue;
            const auto& pick = picks[i];
            const auto ray = match(times + pick.station * width, pick, *pick.time - origin);
            if (!std::isfinite(ray.travel)) continue;
            const double sigma = effective_sigma(pick, ray, error_model);
            const double weight = huber_weight(ray.residual, sigma);
            shift += weight * ray.residual;
            total_weight += weight;
        }
        if (total_weight == 0 || std::abs(shift / total_weight) < 1e-4) break;
        origin += shift / total_weight;
    }
    return origin;
}

void score_candidate(Candidate& candidate, const float* times, const std::vector<Pick>& picks,
                     std::span<const Station> stations, std::size_t width, std::optional<double> fixed_origin,
                     bool ambiguous, const Model* error_model, std::span<const unsigned char> excluded) {
    std::vector<double> starts;
    if (fixed_origin) {
        starts.push_back(*fixed_origin);
    } else {
        std::vector<double> offsets;
        std::vector<double> extra;
        for (std::size_t i = 0; i < picks.size(); ++i) {
            if (!excluded.empty() && excluded[i]) continue;
            const auto& pick = picks[i];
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
        if (!fixed_origin) origin = fit_origin(times, picks, width, origin, error_model, excluded);
        double score = 0;
        std::set<std::size_t> present;
        std::size_t available = 0;
        for (std::size_t i = 0; i < picks.size(); ++i) {
            if (!excluded.empty() && excluded[i]) continue;
            const auto& pick = picks[i];
            const auto ray = match(times + pick.station * width, pick, *pick.time - origin);
            if (std::isfinite(ray.travel)) {
                score += loss(ray.residual / effective_sigma(pick, ray, error_model));
                present.insert(stations[pick.station].location_index);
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
    const SearchOptions& options;
    Json warnings;
    std::size_t skipped_sources = 0;
    std::size_t skipped_pairs = 0;
    std::size_t too_few_stations = 0;
    std::map<std::string_view, std::size_t> filtered_reasons{};
    std::size_t rounds_run = 0;
    std::size_t largest_start_set = 0;
    Candidate best{};
    std::vector<float> best_times{};
    std::vector<std::optional<double>> z_probabilities{};
    std::vector<unsigned char> z_excluded{};
    std::optional<Candidate> before_z{};
    Json uncertainty = nullptr;

    void score(Candidate& candidate, std::span<const float> times, const Model& model);
    void refine();
    void neighborhood(std::span<const Candidate> seeds);
    bool prepare_z_refit(const Model& model);
    void finish_z_refit();
    Json result(const Model& model) const;
};

void LocationSearch::score(Candidate& candidate, std::span<const float> times, const Model& model) {
    score_candidate(candidate, times.data(), picks, stations, model.phases().size(), fixed_origin, unknown_phase,
                    options.use_model_error ? &model : nullptr, z_excluded);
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
        if (seeds.size() == static_cast<std::size_t>(options.max_starts)) break;
    }
    largest_start_set = std::max(largest_start_set, seeds.size());
    xy_step *= 0.55;
    z_step *= 0.65;
    neighborhood(seeds);
}

void LocationSearch::neighborhood(std::span<const Candidate> seeds) {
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

bool LocationSearch::prepare_z_refit(const Model& model) {
    if (!options.use_outlier_z || best_times.empty()) return false;
    const auto width = model.phases().size();
    z_excluded.assign(picks.size(), 0);
    z_probabilities.resize(picks.size());
    std::size_t flagged = 0;
    std::set<std::size_t> retained;
    for (std::size_t i = 0; i < picks.size(); ++i) {
        const auto& pick = picks[i];
        const auto ray = match(best_times.data() + pick.station * width, pick, *pick.time - best.origin);
        if (!std::isfinite(ray.travel)) continue;
        const double probability = outlier_probability(ray, pick, model, options);
        z_probabilities[i] = probability;
        if (probability >= options.outlier_threshold) {
            z_excluded[i] = 1;
            ++flagged;
        } else {
            retained.insert(stations[pick.station].location_index);
        }
    }
    if (flagged == 0) return false;
    if (retained.size() < 4) {
        z_excluded.clear();
        warnings.push_back({{"code", "outlier_z_exclusion_insufficient_stations"}, {"scope", "search"},
                            {"flagged_picks", flagged}});
        return false;
    }
    before_z = best;
    best.score = infinity;
    xy_step = std::min(radius / 4, std::max(2.0, xy_step * 4));
    z_step = std::min(max_z - min_z, std::max(2.0, z_step * 4));
    neighborhood(std::span<const Candidate>(&*before_z, 1));
    return true;
}

void LocationSearch::finish_z_refit() {
    if (!std::isfinite(best.score)) {
        best = *before_z;
        z_excluded.clear();
        warnings.push_back({{"code", "outlier_z_refit_failed"}, {"scope", "search"}});
    }
    before_z.reset();
}

Json LocationSearch::result(const Model& model) const {
    Json issues = warnings;
    if (skipped_sources || skipped_pairs || too_few_stations) {
        issues.push_back({{"code", "search_domain_filtered"}, {"scope", "search"},
                          {"source_candidates", skipped_sources}, {"station_pairs", skipped_pairs},
                          {"candidates_without_four_stations", too_few_stations}, {"by_reason", filtered_reasons}});
    }
    if (best_times.empty()) {
        return {{"error", "no location in the search domain has four stations with supported arrivals"},
                {"warnings", std::move(issues)}};
    }
    const auto position = projection.inverse(best.x, best.y, best.z);
    std::vector<const char*> station_issues;
    for (const auto& station : stations) {
        const auto* issue = pair_issue(position, station, model);
        station_issues.push_back(issue);
        if (issue) warn_station(issues, station, issue);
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
    std::size_t z_exclusions = 0;
    for (std::size_t i = 0; i < picks.size(); ++i) {
        const auto& pick = picks[i];
        const double observed = *pick.time - best.origin;
        const auto ray = match(best_times.data() + pick.station * width, pick, observed);
        auto row = arrival(ray, model, origin, observed);
        row["station_id"] = stations[pick.station].id;
        if (pick.phase) row["requested_phase"] = *pick.phase;
        if (!pick.id.is_null()) row["id"] = pick.id;
        auto& stats = errors[pick.station];
        const bool z_filtered = !z_excluded.empty() && z_excluded[i];
        const bool excluded = z_filtered || !std::isfinite(ray.travel);
        row["z_excluded"] = z_filtered;
        row["z_exclusion_probability"] = !z_probabilities.empty() && z_probabilities[i] ?
                                         Json(*z_probabilities[i]) : Json(nullptr);
        z_exclusions += z_filtered;
        row["excluded"] = excluded;
        row["downweighted"] = false;
        if (excluded) {
            const auto* issue = station_issues[pick.station];
            row["exclusion_reason"] = z_filtered ? "outlier_z" : pick.choices.empty() ? "unsupported_phase" :
                                      (issue ? issue : "unavailable_travel_time");
            ++stats.excluded;
        } else {
            const double sigma = effective_sigma(pick, ray, options.use_model_error ? &model : nullptr);
            row["effective_sigma_s"] = sigma;
            row["downweighted"] = std::abs(ray.residual) > huber_threshold * sigma;
            const double error_squared = ray.residual * ray.residual;
            stats.squared += error_squared;
            squared += error_squared;
            ++stats.used;
        }
        residuals.push_back(std::move(row));
    }
    Json station_errors = Json::array();
    std::size_t station_count = 0;
    for (std::size_t i = 0; i < stations.size(); ++i) {
        const auto& stats = errors[i];
        station_count += stats.used > 0;
        Json rms = stats.used ? Json(std::sqrt(stats.squared / static_cast<double>(stats.used))) : Json(nullptr);
        station_errors.push_back({{"station_id", stations[i].id}, {"rms_s", std::move(rms)},
                                  {"used_picks", stats.used}, {"excluded_picks", stats.excluded}});
    }
    if (uncertainty.is_null()) issues.push_back({{"code", "error_ellipsoid_unavailable"}, {"scope", "uncertainty"}});
    Json result{{"event", to_json(position)}, {"warnings", std::move(issues)},
                {"error_ellipsoid", uncertainty}, {"used_station_count", station_count},
                {"total_station_count", stations.size()}, {"z_excluded_picks", z_exclusions},
                {"search", {{"use_z", options.use_z && min_z != max_z}, {"rounds", rounds_run},
                            {"max_retained_starts", largest_start_set}, {"radius_km", radius}, {"depth_km", {min_z, max_z}}}},
                {"arrivals", std::move(residuals)}, {"station_errors", std::move(station_errors)},
                {"rms_s", std::sqrt(squared / static_cast<double>(best.available))},
                {"used_picks", best.available}, {"total_picks", picks.size()},
                {"objective", best.score}};
    if (origin) result["event"]["origin_time"] = *origin;
    return result;
}

LocationSearch prepare_search(const Json& request, const StationCatalog& catalog, const Model& model,
                              const SearchOptions& options) {
    const auto& all_stations = catalog.stations;
    auto picks = read_picks(request, catalog, model, true);
    std::set<std::size_t> used, eligible;
    bool unknown_phase = false;
    const bool relative = picks.front().relative;
    double time_base = relative ? 0 : *picks.front().time;
    for (const auto& p : picks) {
        if (p.relative != relative) throw std::invalid_argument("all locate picks must use the same time representation");
        used.insert(p.station);
        if (!p.choices.empty() && !all_stations[p.station].projected.issue) eligible.insert(p.station);
        unknown_phase |= !p.phase.has_value();
        if (!relative) time_base = std::min(time_base, *p.time);
    }
    if (used.size() < 4) throw std::invalid_argument("locate requires picks at four or more distinct stations");
    Stations stations;
    std::unordered_map<std::size_t, std::size_t> station_map;
    station_map.reserve(used.size());
    std::map<std::pair<double, double>, std::size_t> station_locations;
    std::set<std::size_t> eligible_locations;
    for (auto i : used) {
        station_map.emplace(i, stations.size());
        stations.push_back(all_stations[i]);
        const auto& p = all_stations[i].position;
        const auto position_key = std::pair{p.lat, std::abs(p.lat) == 90 ? 0 : (p.lon == 180 ? -180 : p.lon)};
        stations.back().location_index = station_locations.try_emplace(position_key, station_locations.size()).first->second;
        if (eligible.contains(i)) {
            stations.back().has_supported_pick = true;
            eligible_locations.insert(stations.back().location_index);
        }
    }
    if (station_locations.size() < 4) throw std::invalid_argument("locate requires four or more distinct station locations");
    for (auto& pick : picks) {
        *pick.time -= time_base;
        pick.station = station_map.at(pick.station);
    }

    const Json config = options.search_for(request);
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
    else if (!eligible.empty()) center = network_center(all_stations, eligible);
    else center = all_stations[*used.begin()].position;
    Projection search({{"type", "aeqd"}, {"units", "km"}, {"lon0", center.lon}, {"lat0", center.lat}});
    double extent = 0;
    for (const auto index : eligible) {
        auto xy = search.forward(all_stations[index].position);
        extent = std::max(extent, std::hypot(xy[0], xy[1]));
    }
    const double radius = optional_number(config, "radius_km", std::clamp(extent * 1.25, 25.0, 250.0));
    const auto limits = model.depth_limits();
    const double requested_min = optional_number(config, "min_depth_km", limits[0]);
    const double requested_max = optional_number(config, "max_depth_km", limits[1]);
    double min_z = std::max(requested_min, limits[0]);
    double max_z = std::min(requested_max, limits[1]);
    if (radius <= 0 || radius > 1000 || min_z > max_z) {
        throw std::invalid_argument("invalid search radius or depth bounds have no overlap with the model");
    }
    Json warnings = Json::array();
    if (min_z != requested_min || max_z != requested_max) {
        warnings.push_back({{"code", "search_depth_clipped"}, {"scope", "search"},
                            {"requested_depth_km", {requested_min, requested_max}}, {"depth_km", {min_z, max_z}}});
    }
    if (!options.use_z) {
        const double fixed_z = options.fixed_depth_km.value_or(min_z);
        if (fixed_z < min_z || fixed_z > max_z) {
            throw std::invalid_argument("fixed_depth_km is outside the permitted search depth");
        }
        min_z = max_z = fixed_z;
    }
    std::optional<double> fixed_origin;
    if (relative) fixed_origin = 0;
    if (event.contains("origin_time")) {
        if (relative) throw std::invalid_argument("omit origin_time when locate picks use travel_time_s");
        fixed_origin = timestamp(event.at("origin_time")) - time_base;
    }

    const auto steps = [](double extent, const std::optional<double>& step, int fallback) {
        if (extent == 0) return 0;
        if (!step) return fallback;
        const auto count = std::ceil(extent / *step);
        if (count > 100000) throw std::invalid_argument("initial grid is too dense; increase search step");
        return std::max(1, static_cast<int>(count));
    };
    const int nx = steps(radius, options.horizontal_step_km, 4);
    const int nz = steps(max_z - min_z, options.depth_step_km, 6);
    if ((2.0 * nx + 1) * (2.0 * nx + 1) * (nz + 1) > 100000) {
        throw std::invalid_argument("initial grid is too dense; increase search step");
    }
    const double xy_step = radius / nx;
    const double z_step = nz == 0 ? 0 : (max_z - min_z) / nz;
    std::vector<Candidate> candidates;
    if (eligible_locations.size() >= 4) {
        for (int i = -nx; i <= nx; ++i) {
            for (int j = -nx; j <= nx; ++j) {
                if (i * i + j * j > nx * nx) continue;
                for (int k = 0; k <= nz; ++k) {
                    candidates.push_back({i * xy_step, j * xy_step, k == nz ? max_z : min_z + k * z_step});
                }
            }
        }
    } else {
        warnings.push_back({{"code", "fewer_than_four_eligible_stations"}, {"scope", "search"},
                            {"eligible_station_locations", eligible_locations.size()}});
        for (const auto& station : stations) {
            if (station.projected.issue) warn_station(warnings, station, station.projected.issue);
        }
    }
    if (eligible_locations.size() >= 4 && initial && event.contains("depth_km")) {
        if (const auto initial_coords = model.coordinates(*initial, true); initial_coords.issue) {
            warnings.push_back({{"code", initial_coords.issue}, {"scope", "initial_source"}});
        } else {
            const auto start = search.forward(*initial);
            if (std::hypot(start[0], start[1]) <= radius && start[2] >= min_z && start[2] <= max_z) {
                candidates.push_back({start[0], start[1], start[2]});
            }
        }
    }
    return {std::move(picks), std::move(stations), std::move(search), std::move(candidates),
            fixed_origin, radius, min_z, max_z, time_base, xy_step, z_step, relative, unknown_phase,
            options, std::move(warnings)};
}

struct InferenceStats {
    std::size_t runs = 0;
    std::size_t mixed_event_runs = 0;
    std::size_t max_rows = 0;
    std::size_t z_refit_runs = 0;
    std::size_t diagnostic_runs = 0;

    void add(const InferenceStats& other) {
        runs += other.runs;
        mixed_event_runs += other.mixed_event_runs;
        max_rows = std::max(max_rows, other.max_rows);
        z_refit_runs += other.z_refit_runs;
        diagnostic_runs += other.diagnostic_runs;
    }
};

InferenceStats run_searches(std::span<LocationSearch* const> searches, const Model& model, int rounds) {
    constexpr std::size_t max_rows = 24576;
    const auto width = model.phases().size();
    struct Work {
        LocationSearch* search;
        Candidate* candidate;
        std::size_t first_row;
        std::size_t rows;
    };
    std::vector<Work> work;
    std::vector<XYZ> sources, receivers;
    std::vector<std::size_t> station_indices, eligible;
    std::vector<float> candidate_times;
    InferenceStats stats;
    bool mixed = false;
    auto flush = [&] {
        if (work.empty()) return;
        const auto times = model.predict(sources, receivers);
        ++stats.runs;
        stats.mixed_event_runs += mixed;
        stats.max_rows = std::max(stats.max_rows, sources.size());
        for (const auto& entry : work) {
            candidate_times.assign(entry.search->stations.size() * width, -1.f);
            for (std::size_t row = entry.first_row; row < entry.first_row + entry.rows; ++row) {
                std::copy_n(times.data() + row * width, width, candidate_times.data() + station_indices[row] * width);
            }
            entry.search->score(*entry.candidate, candidate_times, model);
        }
        work.clear();
        sources.clear();
        receivers.clear();
        station_indices.clear();
        mixed = false;
    };

    for (int round = 0; round < rounds; ++round) {
        std::size_t count = 0;
        for (auto* search : searches) {
            count = std::max(count, search->candidates.size());
            if (!search->candidates.empty()) ++search->rounds_run;
        }
        if (count == 0) break;
        // Round-robin over events so even a partially filled tensor mixes event hypotheses.
        for (std::size_t i = 0; i < count; ++i) {
            for (auto* search : searches) {
                if (i >= search->candidates.size()) continue;
                auto& candidate = search->candidates[i];
                const auto position = search->projection.inverse(candidate.x, candidate.y, candidate.z);
                const auto source = model.coordinates(position, true);
                if (source.issue) {
                    ++search->skipped_sources;
                    ++search->filtered_reasons[source.issue];
                    continue;
                }
                eligible.clear();
                for (std::size_t j = 0; j < search->stations.size(); ++j) {
                    if (const auto* issue = pair_issue(position, search->stations[j], model)) {
                        ++search->skipped_pairs;
                        ++search->filtered_reasons[issue];
                    } else if (search->stations[j].has_supported_pick) {
                        eligible.push_back(j);
                    }
                }
                if (eligible.size() < 4) {
                    ++search->too_few_stations;
                    continue;
                }
                if (sources.size() + eligible.size() > max_rows) flush();
                mixed |= !work.empty() && work.front().search != search;
                work.push_back({search, &candidate, sources.size(), eligible.size()});
                for (auto station : eligible) {
                    station_indices.push_back(station);
                    sources.push_back(source.input);
                    receivers.push_back(search->stations[station].projected.input);
                }
            }
        }
        flush();
        if (round + 1 < rounds) {
            for (auto* search : searches) search->refine();
        }
    }
    return stats;
}

void calculate_uncertainties(std::span<LocationSearch* const> searches, const Model& model, InferenceStats& stats) {
    constexpr double step_km = 0.5;
    constexpr std::size_t max_rows = 24576;
    const auto width = model.phases().size();
    struct Samples {
        LocationSearch* search;
        int dimensions;
        std::array<double, 6> delta{};
        std::array<std::vector<float>, 6> times{};
    };
    struct Work {
        std::size_t event;
        int side;
        std::size_t station;
    };
    std::vector<Samples> samples;
    std::vector<Work> work;
    std::vector<XYZ> sources, receivers;
    auto flush = [&] {
        if (work.empty()) return;
        const auto times = model.predict(sources, receivers);
        ++stats.diagnostic_runs;
        for (std::size_t row = 0; row < work.size(); ++row) {
            const auto& item = work[row];
            auto& output = samples[item.event].times[item.side];
            std::copy_n(times.data() + row * width, width, output.data() + item.station * width);
        }
        work.clear();
        sources.clear();
        receivers.clear();
    };
    for (auto* search : searches) {
        if (search->best_times.empty()) continue;
        const auto& best = search->best;
        const auto location = search->projection.inverse(best.x, best.y, best.z);
        const Projection local({{"type", "aeqd"}, {"units", "km"}, {"lon0", location.lon}, {"lat0", location.lat}});
        const int dimensions = search->min_z == search->max_z ? 2 : 3;
        auto& sample = samples.emplace_back(Samples{search, dimensions});
        for (int axis = 0; axis < dimensions; ++axis) {
            for (int direction = 0; direction < 2; ++direction) {
                const int side = 2 * axis + direction;
                const double shift = direction == 0 ? -step_km : step_km;
                const double depth = axis == 2 ? std::clamp(location.z_km + shift, search->min_z, search->max_z) :
                                                 location.z_km;
                const auto point = local.inverse(axis == 0 ? shift : 0, axis == 1 ? shift : 0, depth);
                sample.delta[side] = axis == 2 ? depth - location.z_km : shift;
                if (std::abs(sample.delta[side]) < 1e-6) continue;
                const auto xyz = model.coordinates(point, true);
                if (xyz.issue) continue;
                auto& times = sample.times[side];
                times.assign(search->stations.size() * width, -1.f);
                for (std::size_t station = 0; station < search->stations.size(); ++station) {
                    const auto& receiver = search->stations[station];
                    if (!receiver.has_supported_pick || pair_issue(point, receiver, model)) continue;
                    if (work.size() >= max_rows) flush();
                    work.push_back({samples.size() - 1, side, station});
                    sources.push_back(xyz.input);
                    receivers.push_back(receiver.projected.input);
                }
            }
        }
    }
    flush();

    for (auto& sample : samples) {
        auto& search = *sample.search;
        std::vector<detail::TravelDerivative> rows;
        std::set<std::size_t> locations;
        for (std::size_t i = 0; i < search.picks.size(); ++i) {
            if (!search.z_excluded.empty() && search.z_excluded[i]) continue;
            const auto& pick = search.picks[i];
            const auto index = pick.station * width;
            const auto ray = match(search.best_times.data() + index, pick, *pick.time - search.best.origin);
            if (!std::isfinite(ray.travel)) continue;
            std::array<double, 3> gradient{};
            bool valid_gradient = true;
            for (int axis = 0; axis < sample.dimensions; ++axis) {
                const int low = 2 * axis, high = low + 1;
                const auto time = [&](int side) {
                    const auto& values = sample.times[side];
                    return values.empty() ? -1.f : values[index + ray.phase];
                };
                const auto t_low = time(low), t_high = time(high);
                if (valid(t_low) && valid(t_high)) {
                    gradient[axis] = (t_high - t_low) / (sample.delta[high] - sample.delta[low]);
                } else if (valid(t_low)) {
                    gradient[axis] = (t_low - ray.travel) / sample.delta[low];
                } else if (valid(t_high)) {
                    gradient[axis] = (t_high - ray.travel) / sample.delta[high];
                } else {
                    valid_gradient = false;
                    break;
                }
            }
            if (valid_gradient) {
                const double sigma = effective_sigma(pick, ray, search.options.use_model_error ? &model : nullptr);
                rows.push_back({gradient, ray.residual, huber_weight(ray.residual, sigma)});
                locations.insert(search.stations[pick.station].location_index);
            }
        }
        if (locations.size() < 4) continue;
        search.uncertainty = detail::error_ellipsoid(rows, sample.dimensions, !search.fixed_origin);
        if (!search.uncertainty.is_null()) {
            const auto& best = search.best;
            search.uncertainty["center"] = to_json(search.projection.inverse(best.x, best.y, best.z));
            search.uncertainty["used_station_locations"] = locations.size();
        }
    }
}

InferenceStats complete_searches(std::span<LocationSearch* const> searches, const Model& model, const SearchOptions& options) {
    auto stats = run_searches(searches, model, options.rounds);
    if (options.use_outlier_z) {
        std::vector<LocationSearch*> refits;
        for (auto* search : searches) {
            if (search->prepare_z_refit(model)) refits.push_back(search);
        }
        if (!refits.empty()) {
            constexpr int refit_rounds = 4;
            auto refit = run_searches(refits, model, refit_rounds);
            refit.z_refit_runs = refit.runs;
            stats.add(refit);
            for (auto* search : refits) search->finish_z_refit();
        }
    }
    calculate_uncertainties(searches, model, stats);
    return stats;
}

Json locate(const Json& request, const StationCatalog& catalog, const Model& model, const SearchOptions& options) {
    auto search = prepare_search(request, catalog, model, options);
    const std::array searches{&search};
    complete_searches(searches, model, options);
    return search.result(model);
}

constexpr std::size_t event_window = 128;

struct BatchEvent {
    std::size_t input_line = 0;
    Json id;
    std::optional<LocationSearch> search;
    Json result;
};

void prepare_batch_event(BatchEvent& entry, const Json& event, const StationCatalog& catalog,
                         const Model& model, const SearchOptions& options, bool allow_inline_stations) {
    try {
        if (!event.is_object()) throw std::invalid_argument("each batch event must be an object");
        if (event.contains("id")) entry.id = event.at("id");
        if (event.contains("stations")) {
            if (!allow_inline_stations) throw std::invalid_argument("stations belong in the station catalog");
            entry.search.emplace(prepare_search(event, read_stations(event, model), model, options));
        } else {
            if (catalog.stations.empty()) throw std::invalid_argument("provide batch or event stations");
            entry.search.emplace(prepare_search(event, catalog, model, options));
        }
    } catch (const std::exception& error) {
        entry.result = {{"error", error.what()}};
    }
}

InferenceStats solve_batch_window(std::span<BatchEvent> entries, const Model& model,
                                  const SearchOptions& options, std::size_t& active_events) {
    std::vector<LocationSearch*> searches;
    searches.reserve(entries.size());
    for (auto& entry : entries) {
        if (entry.search) searches.push_back(&*entry.search);
    }
    active_events = searches.size();
    const auto stats = complete_searches(searches, model, options);
    for (auto& entry : entries) {
        if (entry.search) {
            try {
                entry.result = entry.search->result(model);
            } catch (const std::exception& error) {
                entry.result = {{"error", error.what()}};
            }
        }
        if (!entry.id.is_null()) entry.result["id"] = std::move(entry.id);
    }
    return stats;
}

Json inference_json(const InferenceStats& stats) {
    return {{"runs", stats.runs}, {"mixed_event_runs", stats.mixed_event_runs}, {"max_rows", stats.max_rows},
            {"z_refit_runs", stats.z_refit_runs}, {"diagnostic_runs", stats.diagnostic_runs}};
}

Json locate_batch(const Json& request, const Model& model, const SearchOptions& options) {
    constexpr std::size_t max_events = 1000;
    if (request.contains("search")) {
        throw std::invalid_argument("move search from the pick JSON to --locator-config");
    }
    const auto& events = request.at("events");
    if (!events.is_array() || events.empty() || events.size() > max_events) {
        throw std::invalid_argument("events must be an array with 1 to 1000 entries");
    }
    const auto catalog = request.contains("stations") ? read_stations(request, model) : StationCatalog{};
    Json results = Json::array();
    auto& output = results.get_ref<Json::array_t&>();
    output.reserve(events.size());
    InferenceStats stats;
    std::size_t windows = 0;
    std::size_t max_active_events = 0;
    for (std::size_t begin = 0; begin < events.size(); begin += event_window) {
        const auto end = std::min(begin + event_window, events.size());
        std::vector<BatchEvent> entries(end - begin);
        for (std::size_t i = begin; i < end; ++i) {
            prepare_batch_event(entries[i - begin], events[i], catalog, model, options, true);
        }
        std::size_t active_events;
        stats.add(solve_batch_window(entries, model, options, active_events));
        ++windows;
        max_active_events = std::max(max_active_events, active_events);
        for (auto& entry : entries) output.push_back(std::move(entry.result));
    }
    auto report = inference_json(stats);
    report["event_windows"] = windows;
    report["max_active_events"] = max_active_events;
    return {{"events", std::move(results)}, {"inference", std::move(report)}};
}

bool blank_line(const std::string& line) {
    return line.find_first_not_of(" \t\r") == std::string::npos;
}

StationCatalog read_station_jsonl(std::istream& input, const Model& model) {
    StationCatalog catalog;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (blank_line(line)) continue;
        try {
            catalog.add(Json::parse(line), model);
        } catch (const std::exception& error) {
            throw std::invalid_argument("station JSONL line " + std::to_string(line_number) + ": " + error.what());
        }
    }
    if (!input.eof() || input.bad()) throw std::runtime_error("could not read station JSONL");
    if (catalog.stations.empty()) throw std::invalid_argument("station JSONL contains no stations");
    return catalog;
}

std::string event_id_key(const Json& id) {
    if (id.is_number_integer()) return id.dump();
    if (id.is_string()) {
        auto value = id.get<std::string>();
        if (!value.empty()) return value;
    }
    throw std::invalid_argument("event id must be a nonempty string or an integer");
}

void write_location_jsonl(std::istream& input, std::ostream& output, const StationCatalog& catalog,
                          const Model& model, const SearchOptions& options) {
    const auto& metadata = model.metadata();
    const Json common_metadata{{"schema_version", 1}, {"model", metadata.at("name")},
                               {"onnx", metadata.at("onnx")}, {"device", model.device()},
                               {"projection", metadata.at("projection")}, {"time_format", "unix_seconds"}};
    std::vector<BatchEvent> entries;
    entries.reserve(event_window);
    std::set<std::string> ids;
    std::string line;
    std::size_t line_number = 0;
    std::size_t window = 0;
    auto flush = [&] {
        if (entries.empty()) return;
        std::size_t active_events;
        const auto stats = solve_batch_window(entries, model, options, active_events);
        auto record_metadata = common_metadata;
        auto report = inference_json(stats);
        report["window"] = ++window;
        report["event_count"] = entries.size();
        report["active_events"] = active_events;
        record_metadata["inference"] = std::move(report);
        for (auto& entry : entries) {
            if (!entry.result.contains("id")) entry.result["id"] = nullptr;
            record_metadata["input_line"] = entry.input_line;
            entry.result["metadata"] = record_metadata;
            output << entry.result.dump(-1, ' ', false, Json::error_handler_t::replace) << '\n';
        }
        output.flush();
        if (!output) throw std::runtime_error("could not write location JSONL");
        entries.clear();
    };
    while (std::getline(input, line)) {
        ++line_number;
        if (blank_line(line)) continue;
        auto& entry = entries.emplace_back();
        entry.input_line = line_number;
        try {
            const auto event = Json::parse(line);
            if (!event.is_object()) throw std::invalid_argument("each event JSONL record must be an object");
            const auto key = event_id_key(event.at("id"));
            entry.id = event.at("id");
            if (!ids.insert(key).second) throw std::invalid_argument("duplicate event id: " + key);
            prepare_batch_event(entry, event, catalog, model, options, false);
        } catch (const std::exception& error) {
            entry.result = {{"error", error.what()}};
        }
        if (entries.size() == event_window) flush();
    }
    if (!input.eof() || input.bad()) throw std::runtime_error("could not read event JSONL");
    flush();
    if (window == 0) throw std::invalid_argument("event JSONL contains no events");
}

} // namespace

struct Locator::Impl {
    Model model;
    SearchOptions options;
    Impl(const std::filesystem::path& path, const std::string& device, const std::filesystem::path& locator_config)
        : model(path, device), options(SearchOptions::load(locator_config)) {}
};

Locator::Locator(const std::filesystem::path& model, std::string device)
    : Locator(model, std::move(device), {}) {}
Locator::Locator(const std::filesystem::path& model, std::string device,
                 const std::filesystem::path& locator_config)
    : impl_(std::make_unique<Impl>(model, device, locator_config)) {}
Locator::~Locator() = default;
Locator::Locator(Locator&&) noexcept = default;
Locator& Locator::operator=(Locator&&) noexcept = default;

std::vector<std::string> Locator::available_devices() { return Model::available_devices(); }

Json Locator::metadata() const {
    auto result = impl_->model.metadata();
    result["device"] = impl_->model.device();
    result["locator"] = impl_->options.metadata();
    return result;
}

Json Locator::run(const Json& request) const {
    const auto operation = request.value("operation", std::string("predict"));
    if (operation == "info") return metadata();
    const auto& model = impl_->model;
    Json response;
    if (operation == "locate_batch") {
        response = locate_batch(request, model, impl_->options);
    } else if (operation == "predict" || operation == "locate") {
        const auto stations = read_stations(request, model);
        response = operation == "predict" ? predict(request, stations, model) : locate(request, stations, model, impl_->options);
    } else {
        throw std::invalid_argument("operation must be info, predict, locate, or locate_batch");
    }
    response["operation"] = operation;
    response["model"] = model.metadata().at("name");
    response["device"] = model.device();
    return response;
}

void Locator::locate_jsonl(std::istream& stations, std::istream& events, std::ostream& results) const {
    const auto catalog = read_station_jsonl(stations, impl_->model);
    write_location_jsonl(events, results, catalog, impl_->model, impl_->options);
}

std::string Locator::run_json(std::string_view request) const {
    return run(Json::parse(request)).dump();
}

} // namespace seismicx
