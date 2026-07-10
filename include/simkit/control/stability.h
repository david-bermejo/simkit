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

namespace detail {

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

static_assert(requires(
    const Mat<2, 2, double>& A,
    Eigenvalues<2, double>& eigenvalues,
    double& radius
) {
    { eig(A, eigenvalues) } -> std::same_as<bool>;
    { eig(A) } -> std::same_as<Eigenvalues<2, double>>;

    { spectral_radius(A, radius) } -> std::same_as<bool>;
    { spectral_radius(A) } -> std::same_as<double>;

    { is_hurwitz(A) } -> std::same_as<bool>;
    { is_schur_stable(A) } -> std::same_as<bool>;
});

template <typename T>
[[nodiscard]] constexpr bool stability_static_check() noexcept {
    Eigenvalues<2, T> continuous_stable{};
    continuous_stable[0] = ComplexValue<T>{T{-1}, T{ 2}};
    continuous_stable[1] = ComplexValue<T>{T{-1}, T{-2}};

    Eigenvalues<2, T> continuous_unstable{};
    continuous_unstable[0] = ComplexValue<T>{T{-1}, T{0}};
    continuous_unstable[1] = ComplexValue<T>{T{ 0}, T{0}};

    Eigenvalues<2, T> discrete_stable{};
    discrete_stable[0] = ComplexValue<T>{T{0.5}, T{ 0.2}};
    discrete_stable[1] = ComplexValue<T>{T{0.5}, T{-0.2}};

    Eigenvalues<2, T> discrete_unstable{};
    discrete_unstable[0] = ComplexValue<T>{T{1.0}, T{0}};
    discrete_unstable[1] = ComplexValue<T>{T{0.2}, T{0}};

    return is_hurwitz(continuous_stable) &&
          !is_hurwitz(continuous_unstable) &&
           is_schur_stable(discrete_stable) &&
          !is_schur_stable(discrete_unstable);
}

} // namespace detail

static_assert(detail::stability_static_check<double>());

} // namespace simkit::control