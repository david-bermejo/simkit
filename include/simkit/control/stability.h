#pragma once

#include "simkit/math/mat.h"
#include "simkit/math/eigen.h"

#include <array>
#include <concepts>
#include <cstddef>
#include <stdexcept>

namespace simkit::control {

// -----------------------------------------------------------------------------
// Stability checks
// -----------------------------------------------------------------------------

template <std::size_t N, typename T>
    requires std::floating_point<T>
[[nodiscard]] constexpr bool is_hurwitz(
    const Eigenvalues<N, T>& eigenvalues,
    T tolerance = default_tolerance<T>() * T{100}
) noexcept {
    T scale{};

    for (std::size_t i = 0; i < N; ++i) {
        const T real_abs = abs_value(eigenvalues[i].real);
        const T imag_abs = abs_value(eigenvalues[i].imag);

        if (real_abs > scale) {
            scale = real_abs;
        }

        if (imag_abs > scale) {
            scale = imag_abs;
        }
    }

    const T threshold = tolerance * (scale > T{1} ? scale : T{1});

    for (std::size_t i = 0; i < N; ++i) {
        if (!(eigenvalues[i].real < -threshold)) {
            return false;
        }
    }

    return true;
}

template <MatAnyReadable AMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool is_hurwitz(
    const AMat& a,
    std::size_t max_schur_iterations = 0,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    Eigenvalues<N, T> eigenvalues{};

    if (!eig(a, eigenvalues, max_schur_iterations, tolerance)) {
        return false;
    }

    return is_hurwitz(eigenvalues, tolerance);
}

template <std::size_t N, typename T>
    requires std::floating_point<T>
[[nodiscard]] constexpr bool is_schur_stable(
    const Eigenvalues<N, T>& eigenvalues,
    T tolerance = default_tolerance<T>() * T{100}
) noexcept {
    const T radius = spectral_radius(eigenvalues);
    const T threshold = tolerance * (radius > T{1} ? radius : T{1});

    return radius < T{1} - threshold;
}

template <MatAnyReadable AMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool is_schur_stable(
    const AMat& a,
    std::size_t max_schur_iterations = 0,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    Eigenvalues<N, T> eigenvalues{};

    if (!eig(a, eigenvalues, max_schur_iterations, tolerance)) {
        return false;
    }

    return is_schur_stable(eigenvalues, tolerance);
}

} // namespace simkit::control