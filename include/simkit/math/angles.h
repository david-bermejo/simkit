#pragma once

#include "simkit/math/constants.h"

#include <cmath>
#include <concepts>

namespace simkit {

template <std::floating_point T>
[[nodiscard]] constexpr T deg2rad(T degrees) noexcept {
    return degrees * deg_to_rad_factor<T>;
}

template <std::floating_point T>
[[nodiscard]] constexpr T rad2deg(T radians) noexcept {
    return radians * rad_to_deg_factor8<T>;
}

template <std::floating_point T>
[[nodiscard]] inline T wrap_to_2pi(T angle) noexcept {
    const T two_pi = two_pi_v<T>;

    angle = std::fmod(angle, two_pi);

    if (angle < T{}) {
        angle += two_pi;
    }

    return angle;
}

template <std::floating_point T>
[[nodiscard]] inline T wrap_to_pi(T angle) noexcept {
    angle = wrap_to_2pi(angle + pi_v<T>);
    return angle - pi_v<T>;
}

} // namespace simkit