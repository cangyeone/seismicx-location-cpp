#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace seismicx {

class Locator {
public:
    // Devices are cpu, cuda[:index], coreml, or auto.
    explicit Locator(const std::filesystem::path& model, std::string device = "cpu");
    ~Locator();
    Locator(Locator&&) noexcept;
    Locator& operator=(Locator&&) noexcept;

    static std::vector<std::string> available_devices();
    nlohmann::json metadata() const;
    nlohmann::json run(const nlohmann::json& request) const;
    std::string run_json(std::string_view request) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace seismicx
