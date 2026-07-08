#pragma once

#include <concepts>
#include <numbers>

namespace simkit {

template <std::floating_point T>
inline constexpr T pi = std::numbers::pi_v<T>;

template <std::floating_point T>
inline constexpr T two_pi = T{2} * pi<T>;

template <std::floating_point T>
inline constexpr T half_pi = T{0.5} * pi<T>;

template <std::floating_point T>
inline constexpr T deg_to_rad_factor = pi<T> / T{180};

template <std::floating_point T>
inline constexpr T rad_to_deg_factor = T{180} / pi<T>;

} // namespace simkit