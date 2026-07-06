#pragma once

#include "simkit/simulation/system_config.h"
#include "simkit/simulation/system_concepts.h"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace simkit {

namespace detail {

template <typename Derived>
consteval void require_system() {
    static_assert(
        System<Derived>,
        "SystemBase<Derived> requires Derived to satisfy simkit::System."
    );
}

} // namespace detail

// -----------------------------------------------------------------------------
// SystemBase<Derived>
//
// Derived must provide:
//   struct Input;
//   struct Output;
//
//   void step(double t, double dt, const Input& input);
//   void output(double t, Output& output) const;
// -----------------------------------------------------------------------------

template <typename Derived>
class SystemBase {
public:
    SystemConfig& config() noexcept {
        return config_;
    }

    const SystemConfig& config() const noexcept {
        return config_;
    }

    void setConfig(const SystemConfig& config) noexcept {
        config_ = config;
    }

    template <typename Input, typename Callback>
    void simulate(const Input& input, Callback&& callback) {
        using SystemInput = typename Derived::Input;
        using Output = typename Derived::Output;

        static_assert(
            std::same_as<std::remove_cvref_t<Input>, SystemInput>,
            "SystemBase<Derived>::simulate requires input to be Derived::Input."
        );

        static_assert(
            std::invocable<Callback&, double, Output&>,
            "SystemBase<Derived>::simulate requires callback(t, output) to be valid."
        );

        validateConfig();

        auto& system = derived();

        Output output{};

        double t = config_.t0;
        std::size_t stepCount = 0;

        if (config_.logInitialOutput) {
            system.output(t, output);
            callback(t, output);
        }

        while (t < config_.tf) {
            const double dt = std::min(
                config_.solver.fixedStep,
                config_.tf - t
            );

            system.step(t, dt, input);

            t += dt;
            ++stepCount;

            if (t < config_.tf || config_.logFinalOutput) {
                system.output(t, output);
                callback(t, output);
            }
        }
    }

protected:
    SystemBase() {
        detail::require_system<Derived>();
    }

    explicit SystemBase(const SystemConfig& config) noexcept
        : config_{config}
    {
        detail::require_system<Derived>();
    }

private:
    Derived& derived() noexcept {
        return static_cast<Derived&>(*this);
    }

    const Derived& derived() const noexcept {
        return static_cast<const Derived&>(*this);
    }

    void validateConfig() const {
        if (config_.tf < config_.t0) {
            throw std::logic_error{
                "SystemConfig requires tf >= t0."
            };
        }

        if (config_.solver.fixedStep <= 0.0) {
            throw std::logic_error{
                "SystemConfig requires fixedStep > 0."
            };
        }
    }

private:
    SystemConfig config_{};
};

} // namespace simkit