#include <seismicx/location.hpp>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using nlohmann::json;

struct Arguments {
    fs::path model;
    fs::path models_dir;
    std::string preset;
    std::string device = "cpu";
    std::string input = "-";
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
        if (key == "--model") result.model = value();
        else if (key == "--preset") result.preset = value();
        else if (key == "--models-dir") result.models_dir = value();
        else if (key == "--device") result.device = value();
        else if (key == "--input") result.input = value();
        else if (key == "--info") result.info = true;
        else if (key == "--list-devices") result.devices = true;
        else if (key == "--help" || key == "-h") result.help = true;
        else throw std::invalid_argument("unknown argument: " + key);
    }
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
    const auto filename = args.preset + ".onnx";
    if (!args.models_dir.empty()) return args.models_dir / filename;
    const std::array<fs::path, 4> candidates{fs::path("models"),
        executable.parent_path() / "../share/seismicx-location/models", SEISMICX_INSTALL_MODELS, SEISMICX_MODELS_DIR};
    for (const auto& dir : candidates) {
        if (fs::is_regular_file(dir / filename)) return dir / filename;
    }
    throw std::invalid_argument("preset does not exist: " + args.preset + " (set --models-dir or --model)");
}

json read_input(const std::string& path) {
    if (path == "-") return json::parse(std::cin);
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot open JSON input: " + path);
    return json::parse(stream);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto args = parse(argc, argv);
        if (args.help) {
            std::cout << "Usage: seismicx-locate [--preset ak135 | --model FILE] [--models-dir DIR]\n"
                         "       [--device cpu|cuda[:N]|coreml|auto] [--input FILE|-] [--info | --list-devices]\n";
            return 0;
        }
        if (args.devices) {
            std::cout << json{{"devices", seismicx::Locator::available_devices()}}.dump() << '\n';
            return 0;
        }
        const seismicx::Locator locator(model_path(args, fs::absolute(argv[0])), args.device);
        const auto result = args.info ? locator.metadata() : locator.run(read_input(args.input));
        std::cout << result.dump(2) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cout << json{{"error", error.what()}}.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
        return 1;
    }
}
