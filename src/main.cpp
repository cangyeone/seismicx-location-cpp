#include <seismicx/location.hpp>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using nlohmann::json;

struct Arguments {
    fs::path model;
    fs::path models_dir;
    fs::path locator_config;
    std::string preset;
    std::string device = "cpu";
    std::optional<std::string> input;
    fs::path stations;
    fs::path events;
    bool info = false;
    bool devices = false;
    bool help = false;
};

Arguments parse(int argc, char** argv) {
    Arguments result;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto value = [&] {
            if (++i >= argc) throw std::invalid_argument("missing value for " + key);
            return std::string(argv[i]);
        };
        if (key == "--model" || key == "--model-config") {
            if (!result.model.empty()) throw std::invalid_argument("provide only one model file");
            result.model = value();
            if (key == "--model-config" && result.model.extension() != ".json") {
                throw std::invalid_argument("--model-config requires a JSON file");
            }
        } else if (key == "--locator-config") result.locator_config = value();
        else if (key == "--preset") result.preset = value();
        else if (key == "--models-dir") result.models_dir = value();
        else if (key == "--device") result.device = value();
        else if (key == "--input") result.input = value();
        else if (key == "--stations") result.stations = value();
        else if (key == "--events") result.events = value();
        else if (key == "--info") result.info = true;
        else if (key == "--list-devices") result.devices = true;
        else if (key == "--help" || key == "-h") result.help = true;
        else throw std::invalid_argument("unknown argument: " + key);
    }
    if (result.stations.empty() != result.events.empty()) {
        throw std::invalid_argument("JSONL location requires both --stations and --events");
    }
    if (!result.events.empty() && (result.input || result.info || result.devices)) {
        throw std::invalid_argument("--stations and --events cannot be combined with --input, --info, or --list-devices");
    }
    if (result.stations == "-") throw std::invalid_argument("--stations requires a file path");
    if (!result.model.empty() && !result.preset.empty()) throw std::invalid_argument("provide --model or --preset");
    if (result.preset.empty()) result.preset = "ak135";
    if (!std::all_of(result.preset.begin(), result.preset.end(), [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '.' || c == '_';
        })) {
        throw std::invalid_argument("invalid preset name");
    }
    return result;
}

fs::path model_path(const Arguments& args, const fs::path& executable) {
    if (!args.model.empty()) return args.model;
    const auto find_preset = [&](const fs::path& dir) -> fs::path {
        for (const auto* suffix : {".model.json", ".onnx"}) {
            const auto file = dir / (args.preset + suffix);
            if (fs::is_regular_file(file)) return file;
        }
        return {};
    };
    if (!args.models_dir.empty()) {
        if (const auto file = find_preset(args.models_dir); !file.empty()) return file;
        throw std::invalid_argument("preset does not exist in --models-dir: " + args.preset);
    }
    const std::array<fs::path, 4> candidates{fs::path("models"),
        executable.parent_path() / "../share/seismicx-location/models", SEISMICX_INSTALL_MODELS, SEISMICX_MODELS_DIR};
    for (const auto& dir : candidates) {
        if (const auto file = find_preset(dir); !file.empty()) return file;
    }
    throw std::invalid_argument("preset does not exist: " + args.preset + " (set --models-dir or --model)");
}

json read_input(const std::string& path) {
    if (path == "-") return json::parse(std::cin);
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot open JSON input: " + path);
    return json::parse(stream);
}
void locate_jsonl(const seismicx::Locator& locator, const Arguments& args) {
    std::ifstream stations(args.stations);
    if (!stations) throw std::runtime_error("cannot open station JSONL: " + args.stations.string());
    if (args.events == "-") {
        locator.locate_jsonl(stations, std::cin, std::cout);
    } else {
        std::ifstream events(args.events);
        if (!events) throw std::runtime_error("cannot open event JSONL: " + args.events.string());
        locator.locate_jsonl(stations, events, std::cout);
    }
}

} // namespace

int main(int argc, char** argv) {
    bool jsonl_mode = false;
    try {
        const auto args = parse(argc, argv);
        jsonl_mode = !args.events.empty();
        if (args.help) {
            std::cout << "Usage: seismicx-locate [--preset ak135 | --model-config JSON | --model FILE]\n"
                         "       [--locator-config JSON] [--models-dir DIR]\n"
                         "       [--device cpu|cuda[:N]|coreml|auto]\n"
                         "       [--stations STATIONS.jsonl --events EVENTS.jsonl|-]\n"
                         "       [--input FILE|- | --info | --list-devices]\n";
            return 0;
        }
        if (args.devices) {
            std::cout << json{{"devices", seismicx::Locator::available_devices()}}.dump() << '\n';
            return 0;
        }
        const seismicx::Locator locator(model_path(args, fs::absolute(argv[0])), args.device, args.locator_config);
        if (jsonl_mode) {
            locate_jsonl(locator, args);
            return 0;
        }
        const auto result = args.info ? locator.metadata() : locator.run(read_input(args.input.value_or("-")));
        std::cout << result.dump(2) << '\n';
        return result.contains("error") ? 1 : 0;
    } catch (const std::exception& error) {
        auto& log = jsonl_mode ? std::cerr : std::cout;
        log << json{{"error", error.what()}}.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
        return 1;
    }
}
