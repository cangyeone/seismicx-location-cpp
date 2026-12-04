#include <seismicx/location.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

using nlohmann::json;

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void similar(double a, double b, double tolerance, const char* message) {
    if (std::abs(a - b) > tolerance) {
        throw std::runtime_error(std::string(message) + ": " + std::to_string(a) + " vs " + std::to_string(b));
    }
}

json station(std::string id, double lon, double lat, double elev = 0) {
    return {{"id", std::move(id)}, {"longitude", lon}, {"latitude", lat}, {"elevation_m", elev}};
}
class TempDir {
public:
    TempDir() {
        const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("seismicx-test-" + std::to_string(suffix));
        if (!std::filesystem::create_directory(path)) throw std::runtime_error("cannot create test directory");
    }
    ~TempDir() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
    std::filesystem::path path;
};
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2 || argc == 3, "model directory argument missing");
        const std::filesystem::path models = argv[1];
        const std::string device = argc == 3 ? argv[2] : "cpu";
        TempDir settings;
        const auto options_file = settings.path / "locator.json";
        json options{{"search", {{"radius_km", 100}}}, {"event_search", {{"relative", {{"radius_km", 85}}}}}};
        std::ofstream(options_file) << options;
        seismicx::Locator locator(models / "ak135.onnx", device, options_file);
        json event{{"longitude", 102.5}, {"latitude", 27.5}, {"depth_km", 12.0},
                   {"origin_time", "2026-01-01T08:00:00.125+08:00"}};
        json stations = {station("A", 102.78, 27.61, 300), station("B", 102.38, 27.97),
                         station("C", 101.89, 27.39), station("D", 102.73, 26.86),
                         station("E", 103.71, 27.54), station("F", 101.33, 26.81),
                         station("G", 111.5, 27.5)};
        json request{{"operation", "predict"}, {"event", event}, {"stations", stations}};
        const auto prediction = json::parse(locator.run_json(request.dump()));
        const auto& arrivals = prediction.at("arrivals");
        require(arrivals.size() == 42, "expected six arrival columns per station");
        require(arrivals[0].at("available") == true, "missing P at a nearby station");
        require(arrivals[4].at("travel_time_s").is_null(), "Pn at short distance must be unavailable");
        require(arrivals[28].at("available") == true, "missing Pn at regional station");
        require(arrivals[41].at("travel_time_s").is_null(), "distance limit was ignored");
        similar(arrivals[0].at("predicted_time").get<double>() - arrivals[0].at("travel_time_s").get<double>(),
                1767225600.125, 1e-6, "timezone or fractional second conversion failed");
        for (const auto* units : {"km", "m"}) {
            const seismicx::Locator projected(models / (std::string("ak135-aeqd-") + units + ".onnx"), device);
            require(projected.metadata().at("projection").at("units") == units, "projection metadata mismatch");
            const auto transformed = projected.run(request).at("arrivals");
            for (std::size_t i = 0; i < arrivals.size(); ++i) {
                const auto& a = arrivals[i];
                const auto& b = transformed[i];
                require(a.at("available") == b.at("available"), "projection changed phase availability");
                if (a.at("available") == true) {
                    similar(a.at("travel_time_s"), b.at("travel_time_s"), 0.006, "projection changed travel time");
                }
            }
        }
        for (const auto* preset : {"iasp91", "prem"}) {
            const seismicx::Locator layered(models / (std::string(preset) + ".onnx"), device);
            require(layered.run(request).at("arrivals").size() == 42, "preset failed to predict");
        }
        {
            std::ifstream input(models / "ak135-aeqd-m.model.json");
            auto region = json::parse(input);
            region["onnx"] = std::filesystem::absolute(models / "ak135-aeqd-m.onnx").string();
            region["domain"]["projected_x_km"] = {-20, 50};
            region["domain"]["projected_y_km"] = {-20, 50};
            const auto path = settings.path / "rectangle.model.json";
            std::ofstream(path) << region;
            const seismicx::Locator rectangle(path, device);
            auto query = request;
            query["phases"] = {"P"};
            query["stations"] = {stations[0], stations[1], stations[2]};
            const auto arrivals = rectangle.run(query).at("arrivals");
            require(arrivals[0].at("available") == true, "rectangle rejected an in-domain station");
            require(arrivals[1].at("unavailable_reason") == "projected_xy_out_of_range",
                    "rectangle failed to screen Y outside its range");
            require(arrivals[2].at("unavailable_reason") == "projected_xy_out_of_range",
                    "rectangle failed to screen X outside its range");
        }
        {
            const seismicx::Locator hybrid(models / "regional-hybrid.onnx", device);
            const seismicx::Locator ps(models / "time.real.v1.0.onnx", device);
            const seismicx::Locator four(models / "time.real.pnsn.switch.v1.1.onnx", device);
            const auto full = hybrid.run(request).at("arrivals");
            const auto first = ps.run(request).at("arrivals");
            const auto second = four.run(request).at("arrivals");
            for (std::size_t i = 0; i < stations.size(); ++i) {
                for (std::size_t j = 0; j < 6; ++j) {
                    const auto& expected = j < 2 ? first[i * 2 + j] : second[i * 4 + j - 2];
                    similar(full[i * 6 + j].at("travel_time_s"), expected.at("travel_time_s"),
                            0.003, "combined checkpoint changed a phase prediction");
                }
            }
        }
        {
            auto date_line = request;
            date_line["event"]["longitude"] = 179.99;
            date_line["event"]["latitude"] = 6;
            date_line["stations"] = json::array({station("D", -179.99, 6)});
            const auto ray = locator.run(date_line).at("arrivals").at(0);
            require(ray.at("available") == true, "date line treated as a long separation");
            require(ray.at("travel_time_s").get<double>() < 4, "date line travel time too large");
        }
        const auto elevated = arrivals[0].at("travel_time_s").get<double>();
        request["stations"][0]["elevation_m"] = 0;
        const auto surface = locator.run(request).at("arrivals")[0].at("travel_time_s").get<double>();
        require(elevated > surface + 0.001, "receiver height must affect a direct ray");
        request["stations"] = stations;
        request["picks"] = json::array({{{"station_id", "A"}, {"time", arrivals[1].at("predicted_time")}}});
        auto blind = locator.run(request).at("arrivals")[0];
        similar(blind.at("residual_s"), 0, 1e-6, "timestamp-only phase matching failed");

        request["picks"] = json::array({
            {{"station_id", "A"}, {"time", "2026-01-01T00:00:20.750000Z"}},
            {{"station_id", "A"}, {"time", 1767225620750}},
            {{"station_id", "A"}, {"time", "1767225620.75"}}
        });
        const auto timestamps = locator.run(request).at("arrivals");
        for (const auto& timed : timestamps) {
            require(timed.at("phase") == timestamps[0].at("phase"), "time encoding changed inferred phase");
            similar(timed.at("observed_travel_time_s"), 20.625, 1e-7, "automatic timestamp format");
            similar(timed.at("residual_s"), timestamps[0].at("residual_s"), 1e-7, "time encoding changed residual");
        }

        json picks = json::array();
        for (std::size_t i = 0; i < 6; ++i) {
            for (std::size_t j : {0u, 1u}) {
                const auto& row = arrivals[i * 6 + j];
                picks.push_back({{"station_id", row.at("station_id")}, {"phase", row.at("phase")},
                                 {"time", row.at("predicted_time")}});
            }
        }
        json locate{{"operation", "locate"}, {"stations", stations}, {"picks", picks}};
        auto result = locator.run(locate);
        similar(result.at("event").at("longitude"), 102.5, 0.009, "location longitude");
        similar(result.at("event").at("latitude"), 27.5, 0.009, "location latitude");
        similar(result.at("event").at("depth_km"), 12, 1.3, "location depth");
        similar(result.at("event").at("origin_time"), 1767225600.125, 0.15, "location origin time");
        require(result.at("rms_s").get<double>() < 0.1, "timestamp location RMS too high");

        for (auto& p : locate["picks"]) {
            p["travel_time_s"] = p.at("time").get<double>() - 1767225600.125;
            p.erase("time");
            p.erase("phase");
        }
        result = locator.run(locate);
        similar(result.at("event").at("longitude"), 102.5, 0.009, "unlabelled relative-time longitude");
        similar(result.at("event").at("latitude"), 27.5, 0.009, "unlabelled relative-time latitude");
        similar(result.at("event").at("depth_km"), 12, 1.3, "unlabelled relative-time depth");
        json local_stations = json::array({stations[0], stations[1], stations[2], stations[3], stations[4]});
        json second_event{{"longitude", 102.61}, {"latitude", 27.42}, {"depth_km", 8}};
        const auto second_rays = locator.run({{"event", second_event}, {"stations", local_stations},
                                              {"phases", {"Pg", "Sg"}}}).at("arrivals");
        json relative_picks = json::array();
        for (const auto& row : second_rays) {
            relative_picks.push_back({{"station_id", row.at("station_id")}, {"phase", row.at("phase")},
                                      {"travel_time_s", row.at("travel_time_s")}});
        }
        auto first_picks = picks;
        first_picks.push_back({{"id", "unavailable"}, {"station_id", "A"}, {"phase", "Pn"},
                               {"time", 1767225606.0}});
        first_picks.push_back({{"id", "late"}, {"station_id", "A"}, {"phase", "Pg"},
                               {"time", arrivals[2].at("predicted_time").get<double>() + 5}});
        first_picks.push_back({{"id", "unsupported"}, {"station_id", "A"}, {"phase", "Lg"},
                               {"time", 1767225618.0}});
        json batch_request{{"operation", "locate_batch"}, {"stations", stations},
                           {"events", json::array({
                               {{"id", "absolute"}, {"picks", first_picks}},
                               {{"id", "invalid"}, {"picks", json::array({picks[0]})}},
                               {{"id", "relative"}, {"stations", local_stations}, {"picks", relative_picks}}
                           })}};
        const auto batch = json::parse(locator.run_json(batch_request.dump()));
        require(batch.at("events").size() == 3, "batch omitted an event");
        require(batch.at("inference").at("mixed_event_runs").get<int>() > 0,
                "multi-event search must actually share ONNX calls");
        require(batch.at("inference").at("max_rows").get<int>() > 3000,
                "expected a tensor containing candidates for both events");
        const auto& first = batch.at("events")[0];
        const auto& failed = batch.at("events")[1];
        const auto& second = batch.at("events")[2];
        require(first.at("id") == "absolute" && second.at("id") == "relative", "event output order changed");
        require(failed.at("id") == "invalid" && failed.contains("error"), "invalid event was not isolated");
        similar(first.at("event").at("longitude"), 102.5, 0.015, "batch event 1 longitude");
        similar(first.at("event").at("origin_time"), 1767225600.125, 0.25, "batch event 1 origin");
        similar(second.at("event").at("longitude"), 102.61, 0.009, "batch event 2 longitude");
        similar(second.at("event").at("latitude"), 27.42, 0.009, "batch event 2 latitude");
        similar(second.at("event").at("depth_km"), 8, 1.3, "batch event 2 depth");
        require(!second.at("event").contains("origin_time"), "relative event has an absolute origin");
        similar(second.at("search").at("radius_km"), 85, 1e-9, "per-event search file override");
        require(first.at("used_station_count") == 6, "used station count should count distinct stations");
        const auto& ellipse = first.at("error_ellipsoid");
        require(ellipse.at("dimensions") == 3 && ellipse.at("axes").size() == 3,
                "free depth location must provide a 3D ellipsoid");
        similar(ellipse.at("confidence_level"), 0.95, 1e-10, "ellipsoid confidence level");
        const auto largest_axis = ellipse.at("axes")[0].at("semi_axis_km").get<double>();
        const auto smallest_axis = ellipse.at("axes")[2].at("semi_axis_km").get<double>();
        require(largest_axis >= smallest_axis && smallest_axis > 0, "expected descending positive semi-axes");

        {
            options["use_outlier_z"] = true;
            options["outlier_threshold"] = 0.8;
            const auto z_options = settings.path / "z-locator.json";
            std::ofstream(z_options) << options;
            const seismicx::Locator z_locator(models / "ak135.onnx", device, z_options);
            const auto response = z_locator.run(batch_request);
            const auto& event = response.at("events")[0];
            const auto& z_pick = event.at("arrivals")[13];
            require(z_pick.at("z_excluded") == true && z_pick.at("excluded") == true &&
                    z_pick.at("exclusion_reason") == "outlier_z" &&
                    z_pick.at("z_exclusion_probability").get<double>() >= 0.8,
                    "Z exclusion must report its decision and probability");
            require(event.at("z_excluded_picks").get<int>() >= 1 && event.at("used_station_count") == 6 &&
                    response.at("inference").at("z_refit_runs").get<int>() > 0,
                    "Z outliers must be omitted in a new location fit");
        }
        {
            json many{{"operation", "locate_batch"}, {"stations", stations}, {"events", json::array()}};
            for (int i = 0; i < 1000; ++i) {
                many["events"].push_back({{"id", i}, {"picks", i == 0 || i == 999 ? picks : json::array({picks[0]})}});
            }
            const auto response = locator.run(many);
            require(response.at("events").size() == 1000 && response.at("inference").at("event_windows") == 8,
                    "1,000 events should use bounded search windows");
            const auto& events = response.at("events");
            require(events.front().at("id") == 0 && events.back().at("id") == 999 &&
                    events.front().contains("event") && events.back().contains("event") &&
                    events[127].contains("error") && events[128].contains("error"),
                    "window boundaries must preserve positions and failure isolation");
            auto misplaced = locate;
            misplaced["search"] = {{"radius_km", 30}};
            bool rejected = false;
            try {
                const auto result = locator.run(misplaced);
                (void)result;
            } catch (const std::invalid_argument& e) {
                rejected = std::string(e.what()).find("--locator-config") != std::string::npos;
            }
            require(rejected, "an observation file cannot supply the search range");
        }
        {
            std::stringstream station_lines, event_lines, output;
            for (const auto& station : stations) station_lines << station.dump() << '\n';
            event_lines << '\n';
            auto absolute = batch_request.at("events")[0];
            auto relative = batch_request.at("events")[2];
            relative.erase("stations");
            event_lines << absolute.dump() << '\n' << relative.dump() << '\n';
            auto missing = json{{"id", "missing"}, {"picks", json::array({picks[0]})}};
            missing["picks"][0]["station_id"] = "UNLISTED";
            event_lines << missing.dump() << "\n{\n" << absolute.dump() << '\n';
            event_lines << json{{"id", "inline"}, {"stations", stations}, {"picks", picks}}.dump() << '\n';
            for (int i = 6; i < 128; ++i) {
                event_lines << json{{"id", i}, {"picks", json::array({picks[0]})}}.dump() << '\n';
            }
            absolute["id"] = "last";
            event_lines << absolute.dump();
            locator.locate_jsonl(station_lines, event_lines, output);

            std::vector<json> records;
            for (std::string line; std::getline(output, line);) records.push_back(json::parse(line));
            require(records.size() == 129, "JSONL must return one row for each nonempty input line");
            require(records[0].at("id") == "absolute" && records[1].at("id") == "relative" &&
                    records.back().at("id") == "last" && records.back().contains("event"),
                    "JSONL must preserve event order across windows");
            require(records[0].at("metadata").at("input_line") == 2 &&
                    records[0].at("metadata").at("model") == "ak135" &&
                    records[0].at("metadata").at("device") == device &&
                    records[0].at("metadata").at("inference").at("mixed_event_runs").get<int>() > 0 &&
                    records.back().at("metadata").at("inference").at("window") == 2,
                    "JSONL location metadata or actual cross-event batching missing");
            require(records[2].at("error").get<std::string>().find("UNLISTED") != std::string::npos &&
                    records[3].at("id").is_null() && records[3].contains("error") &&
                    records[4].at("error").get<std::string>().find("duplicate") != std::string::npos &&
                    records[5].at("error").get<std::string>().find("station catalog") != std::string::npos,
                    "invalid JSONL records must be isolated without losing later events");
            similar(records[0].at("event").at("longitude"), first.at("event").at("longitude"), 1e-6,
                    "separate station file changed the location");
            similar(records[1].at("event").at("latitude"), second.at("event").at("latitude"), 1e-6,
                    "shared station file changed a second event");
        }
        {
            const auto row = stations[0].dump() + "\n";
            std::istringstream stations_in(row + row), events_in;
            std::ostringstream output;
            bool rejected = false;
            try {
                locator.locate_jsonl(stations_in, events_in, output);
            } catch (const std::invalid_argument& error) {
                rejected = std::string(error.what()).find("station JSONL line 2: duplicate") != std::string::npos;
            }
            require(rejected && output.str().empty(), "duplicate station IDs must fail before locator output");
        }
        const auto& unavailable = first.at("arrivals")[12];
        const auto& late = first.at("arrivals")[13];
        const auto& unsupported = first.at("arrivals")[14];
        require(unsupported.at("excluded") == true && unsupported.at("exclusion_reason") == "unsupported_phase",
                "unsupported phase must be excluded from the fit");
        require(unavailable.at("requested_phase") == "Pn" && unavailable.at("excluded") == true &&
                unavailable.at("exclusion_reason") == "unavailable_travel_time" &&
                unavailable.at("residual_s").is_null() && unavailable.at("absolute_error_s").is_null(),
                "unavailable phase must carry exclusion details");
        require(late.at("excluded") == false && late.at("downweighted") == true,
                "Huber downweighting must be distinct from exclusion");
        similar(late.at("absolute_error_s"), std::abs(late.at("residual_s").get<double>()), 1e-8,
                "absolute residual mismatch");
        similar(late.at("residual_s"),
                late.at("observed_travel_time_s").get<double>() - late.at("travel_time_s").get<double>(), 1e-8,
                "observed and predicted travel-time difference mismatch");
        const auto& station_a = first.at("station_errors")[0];
        require(station_a.at("station_id") == "A" && station_a.at("used_picks") == 3 &&
                station_a.at("excluded_picks") == 2, "wrong station-level counts");
        const auto picked = first.at("arrivals");
        const auto a_rms = std::hypot(picked[0].at("residual_s").get<double>(), picked[1].at("residual_s").get<double>(),
                                      late.at("residual_s").get<double>()) /
                           std::sqrt(3.0);
        similar(station_a.at("rms_s"), a_rms, 1e-8, "wrong station RMS");
        {
            const auto descriptor = models / "ak135.model.json";
            TempDir tmp;
            std::ifstream fixed_sample(models.parent_path() / "examples/locator-options.json");
            auto fixed_settings = json::parse(fixed_sample);
            fixed_settings["search"] = {{"radius_km", 100}, {"min_depth_km", -5}, {"max_depth_km", 35},
                                        {"center", {{"longitude", 102.5}, {"latitude", 27.5}}}};
            const auto fixed_file = tmp.path / "fixed.json";
            std::ofstream(fixed_file) << fixed_settings;
            const seismicx::Locator configured(descriptor, device, fixed_file);
            json fixed_request{{"operation", "locate"}, {"stations", stations}, {"picks", picks}};
            fixed_request["picks"].push_back({{"station_id", "G"}, {"phase", "P"}, {"time", 1767225750}});
            const auto fixed = configured.run(fixed_request);
            similar(fixed.at("event").at("depth_km"), 12, 1e-9, "fixed depth not applied");
            require(fixed.at("search").at("use_z") == false && fixed.at("search").at("rounds") == 10 &&
                    fixed.at("search").at("max_retained_starts") == 5, "locator settings not applied");
            require(fixed.at("warnings")[0].at("code") == "search_depth_clipped",
                    "out-of-domain search depth was not reported");
            require(fixed.at("error_ellipsoid").at("dimensions") == 2 &&
                    fixed.at("error_ellipsoid").at("axes").size() == 2,
                    "fixed source depth should return a horizontal ellipse");
            const auto& outside_pick = fixed.at("arrivals").back();
            require(outside_pick.at("excluded") == true &&
                    outside_pick.at("exclusion_reason") == "epicentral_distance_out_of_range",
                    "locate did not exclude an out-of-domain station before inference");
            const auto mae = configured.metadata().at("travel_time_error_s").at("phase_mae").at("P").get<double>();
            similar(fixed.at("arrivals")[0].at("effective_sigma_s"), std::hypot(0.5, mae), 1e-8,
                    "phase error was not used in the fit");

            std::ifstream stream(descriptor);
            auto contract = json::parse(stream);
            contract["onnx"] = std::filesystem::absolute(models / "ak135.onnx").string();
            contract["domain"]["longitude_deg"] = {102.2, 103.0};
            contract["domain"]["latitude_deg"] = {26.6, 28.0};
            contract["domain"]["distance_km"] = {0, 55};
            const auto region = tmp.path / "region.model.json";
            std::ofstream(region) << contract;
            const auto empty_options = tmp.path / "empty.json";
            std::ofstream(empty_options) << " ";
            const seismicx::Locator restricted(region, device, empty_options);
            require(restricted.metadata().at("locator").at("use_z") == true, "empty locator options require defaults");
            json query{{"event", event}, {"phases", {"P"}}, {"stations", json::array({
                stations[0], station("outside-longitude", 103.4, 27.5),
                station("outside-distance", 102.95, 27.94),
                station("outside-elevation", 102.72, 27.59, 3500)
            })}};
            const auto screened = restricted.run(query);
            require(screened.at("arrivals")[0].at("available") == true, "in-domain station was discarded");
            require(screened.at("warnings").size() == 3, "range filtering warnings missing");
            for (const auto& warning : screened.at("warnings")) {
                require(warning.at("scope") == "station", "unexpected warning scope");
            }
            require(screened.at("arrivals")[1].at("unavailable_reason") == "longitude_out_of_range" &&
                    screened.at("arrivals")[2].at("unavailable_reason") == "epicentral_distance_out_of_range" &&
                    screened.at("arrivals")[3].at("unavailable_reason") == "station_depth_out_of_range",
                    "range filtering reasons do not match the domain");
            query["event"]["depth_km"] = 38;
            const auto outside = restricted.run(query);
            require(outside.at("warnings")[0].at("code") == "source_depth_out_of_range" &&
                    outside.at("arrivals")[0].at("travel_time_s").is_null(), "source bounds were not enforced");

            contract["projection"] = {{"type", "aeqd"}, {"units", "km"}, {"lon0", 102.5}, {"lat0", 27.5}};
            std::ofstream(region) << contract;
            bool rejected = false;
            try {
                const seismicx::Locator wrong_projection(region, device);
            } catch (const std::invalid_argument& e) {
                rejected = std::string(e.what()).find("projection") != std::string::npos;
            }
            require(rejected, "model accepted a mismatched projection");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
