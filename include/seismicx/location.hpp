#pragma once

#include <filesystem>
#include <iosfwd>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace seismicx {

class Locator {
public:
    // Model accepts a descriptor JSON or ONNX. Devices are cpu, cuda[:index], coreml, or auto.
    explicit Locator(const std::filesystem::path& model, std::string device = "cpu");
    Locator(const std::filesystem::path& model, std::string device,
            const std::filesystem::path& locator_config);
    ~Locator();
    Locator(Locator&&) noexcept;
    Locator& operator=(Locator&&) noexcept;

    static std::vector<std::string> available_devices();
    nlohmann::json metadata() const;
    nlohmann::json run(const nlohmann::json& request) const;
    std::string run_json(std::string_view request) const;
    // Read independent station and event streams, then emit one result per event line.
    void locate_jsonl(std::istream& stations, std::istream& events, std::ostream& results) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace seismicx
