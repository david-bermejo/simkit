#pragma once

#include <concepts>
#include <limits>

namespace simkit {

template <std::floating_point T>
[[nodiscard]] constexpr T default_tolerance() noexcept {
    return T{100} * std::numeric_limits<T>::epsilon();
}

} // namespace simkit
