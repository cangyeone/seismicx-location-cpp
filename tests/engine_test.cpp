#include <seismicx/location.hpp>

#include <cmath>
#include <filesystem>
#include <iostream>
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
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2 || argc == 3, "model directory argument missing");
        const std::filesystem::path models = argv[1];
        const std::string device = argc == 3 ? argv[2] : "cpu";
        seismicx::Locator locator(models / "ak135.onnx", device);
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

        json picks = json::array();
        for (std::size_t i = 0; i < 6; ++i) {
            for (std::size_t j : {0u, 1u}) {
                const auto& row = arrivals[i * 6 + j];
                picks.push_back({{"station_id", row.at("station_id")}, {"phase", row.at("phase")},
                                 {"time", row.at("predicted_time")}});
            }
        }
        json locate{{"operation", "locate"}, {"stations", stations}, {"picks", picks},
                    {"search", {{"radius_km", 100}}}};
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
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
