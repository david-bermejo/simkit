#pragma once

#include "simkit/simulation/system_config.h"

#include <concepts>

namespace simkit {

template <typename S>
concept HasSystemIO =
    requires {
        typename S::Input;
        typename S::Output;
    };

template <typename S>
concept HasSystemConfig =
    requires(
        S& system,
        const S& csystem,
        const SystemConfig& config
    ) {
        { system.config() } -> std::same_as<SystemConfig&>;
        { csystem.config() } -> std::same_as<const SystemConfig&>;
        { system.setConfig(config) } -> std::same_as<void>;
    };

template <typename S>
concept System =
    HasSystemIO<S> &&
    HasSystemConfig<S> &&
    requires(
        S& system,
        const S& csystem,
        double t,
        double dt,
        const typename S::Input& input,
        typename S::Output& output
    ) {
        { system.step(t, dt, input) } -> std::same_as<void>;
        { csystem.output(t, output) } -> std::same_as<void>;
    };

} // namespace simkit