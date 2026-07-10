#pragma once

#include <concepts>
#include <limits>

namespace simkit {

template <std::floating_point T>
[[nodiscard]] constexpr T default_tolerance() noexcept {
    return T{100} * std::numeric_limits<T>::epsilon();
}

template <std::floating_point T>
[[nodiscard]] constexpr T abs_value(T value) noexcept {
    return value < T{} ? -value : value;
}

template <typename T>
[[nodiscard]] constexpr bool scalar_near(T a, T b, T tolerance) noexcept {
    return abs_value(a - b) <= tolerance;
}

namespace detail {

template <std::floating_point T>
[[nodiscard]] constexpr bool is_finite_scalar(T value) noexcept {
    return value == value &&
           value <= std::numeric_limits<T>::max() &&
           value >= std::numeric_limits<T>::lowest();
}

template <std::floating_point T>
[[nodiscard]] constexpr T sqrt_tolerance() noexcept {
    return std::numeric_limits<T>::epsilon() * T{8};
}

template <std::floating_point T>
[[nodiscard]] constexpr T sqrt_constexpr_impl(
    T x,
    T tolerance = sqrt_tolerance<T>(),
    int max_iterations = 64
) noexcept {
    if (x != x) {
        return x; // NaN
    }

    if (x < T{}) {
        return std::numeric_limits<T>::quiet_NaN();
    }

    if (x == T{} || x == std::numeric_limits<T>::infinity()) {
        return x;
    }

    // Scale x into a numerically friendly interval.
    // sqrt(x) = scale * sqrt(z)
    T z = x;
    T scale = T{1};

    while (z > T{4}) {
        z *= T{0.25};
        scale *= T{2};
    }

    while (z < T{0.25}) {
        z *= T{4};
        scale *= T{0.5};
    }

    // z is now roughly in [0.25, 4], so this initial guess is decent.
    T y = z >= T{1} ? z : T{1};

    for (int i = 0; i < max_iterations; ++i) {
        const T next = T{0.5} * (y + z / y);
        const T diff = abs_value(next - y);
        const T threshold = tolerance * (next > T{1} ? next : T{1});

        y = next;

        if (diff <= threshold) {
            break;
        }
    }

    return scale * y;
}

} // namespace detail

template <std::floating_point T>
[[nodiscard]] constexpr T sqrt_value(T x) noexcept {
    if consteval {
        return detail::sqrt_constexpr_impl(x);
    } else {
        return std::sqrt(x);
    }
}

template <std::floating_point T>
[[nodiscard]] constexpr T hypot_value(T x, T y) noexcept {
    if consteval {
        return sqrt_value(x * x + y * y);
    } else {
        return std::hypot(x, y);
    }
}

} // namespace simkit
