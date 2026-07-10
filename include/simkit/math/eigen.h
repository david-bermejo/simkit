#pragma once

#include "simkit/math/mat.h"
#include "simkit/math/schur.h"

#include <array>
#include <concepts>
#include <cstddef>
#include <stdexcept>

namespace simkit {

// -----------------------------------------------------------------------------
// Eigenvalue storage
// -----------------------------------------------------------------------------

template <typename T>
struct ComplexValue {
    T real{};
    T imag{};
};

template <std::size_t N, typename T = double>
struct Eigenvalues {
    std::array<ComplexValue<T>, N> values{};

    [[nodiscard]] constexpr ComplexValue<T>& operator[](std::size_t i) noexcept {
        return values[i];
    }

    [[nodiscard]] constexpr const ComplexValue<T>& operator[](std::size_t i) const noexcept {
        return values[i];
    }

    [[nodiscard]] static constexpr std::size_t size() noexcept {
        return N;
    }
};

// -----------------------------------------------------------------------------
// Eigenvalues from real Schur form
// -----------------------------------------------------------------------------
//
// For real Schur T, eigenvalues are read from:
// - 1x1 diagonal blocks:
//       lambda = T(i,i)
// - 2x2 blocks:
//       [a b]
//       [c d]
//
//       alpha = 0.5 * (a + d)
//       det   = a*d - b*c
//       beta² = det - alpha²
//
//       lambda = alpha ± i beta
//

template <MatAnyReadable SMat>
    requires (mat_rows_v<SMat> == mat_cols_v<SMat>) &&
             std::floating_point<mat_value_t<SMat>>
[[nodiscard]] constexpr bool eigenvalues_from_real_schur(
    const SMat& s,
    Eigenvalues<mat_rows_v<SMat>, mat_value_t<SMat>>& eigenvalues,
    mat_value_t<SMat> tolerance = default_tolerance<mat_value_t<SMat>>() * mat_value_t<SMat>{100}
) noexcept {
    using T = mat_value_t<SMat>;

    constexpr std::size_t N = mat_rows_v<SMat>;

    eigenvalues = {};

    if (!is_finite(s)) {
        return false;
    }

    const T scale = simkit::detail::max_abs_entry(s);
    const T threshold = tolerance * (scale > T{1} ? scale : T{1});
    const T threshold2 = threshold * threshold;

    for (std::size_t i = 0; i < N;) {
        const bool has_next = i + 1 < N;
        const bool is_block_2x2 = has_next && abs_value(s(i + 1, i)) > threshold;

        if (is_block_2x2) {
            const T a = s(i, i);
            const T b = s(i, i + 1);
            const T c = s(i + 1, i);
            const T d = s(i + 1, i + 1);

            const T alpha = T{0.5} * (a + d);
            const T det = a * d - b * c;
            const T beta2 = det - alpha * alpha;

            if (beta2 > threshold2) {
                const T beta = sqrt_value(beta2);

                eigenvalues[i] = ComplexValue<T>{alpha, beta};
                eigenvalues[i + 1] = ComplexValue<T>{alpha, -beta};
            } else {
                // Degenerate/near-real 2x2 block.
                const T gamma2 = beta2 < T{} ? -beta2 : T{};
                const T gamma = gamma2 > threshold2 ? sqrt_value(gamma2) : T{};

                eigenvalues[i] = ComplexValue<T>{alpha + gamma, T{}};
                eigenvalues[i + 1] = ComplexValue<T>{alpha - gamma, T{}};
            }

            i += 2;
        } else {
            eigenvalues[i] = ComplexValue<T>{s(i, i), T{}};
            ++i;
        }
    }

    return true;
}

template <MatAnyReadable SMat>
    requires (mat_rows_v<SMat> == mat_cols_v<SMat>) &&
             std::floating_point<mat_value_t<SMat>>
[[nodiscard]] inline auto eigenvalues_from_real_schur(
    const SMat& s,
    mat_value_t<SMat> tolerance = default_tolerance<mat_value_t<SMat>>() * mat_value_t<SMat>{100}
) {
    using T = mat_value_t<SMat>;

    constexpr std::size_t N = mat_rows_v<SMat>;

    Eigenvalues<N, T> eigenvalues{};

    if (!eigenvalues_from_real_schur(s, eigenvalues, tolerance)) {
        throw std::runtime_error{
            "eigenvalues_from_real_schur() failed: invalid real Schur matrix."
        };
    }

    return eigenvalues;
}

// -----------------------------------------------------------------------------
// eig(A): eigenvalues through real Schur
// -----------------------------------------------------------------------------

template <MatAnyReadable AMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool eig(
    const AMat& a,
    Eigenvalues<mat_rows_v<AMat>, mat_value_t<AMat>>& eigenvalues,
    std::size_t max_schur_iterations = 0,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    eigenvalues = {};

    if (!is_finite(a)) {
        return false;
    }

    Mat<N, N, T> q{};
    Mat<N, N, T> s{};

    if (!real_schur(a, q, s, max_schur_iterations, tolerance)) {
        return false;
    }

    return eigenvalues_from_real_schur(s, eigenvalues, tolerance);
}

template <MatAnyReadable AMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] inline auto eig(
    const AMat& a,
    std::size_t max_schur_iterations = 0,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    Eigenvalues<N, T> eigenvalues{};

    if (!eig(a, eigenvalues, max_schur_iterations, tolerance)) {
        throw std::runtime_error{
            "eig() failed: real Schur decomposition did not converge."
        };
    }

    return eigenvalues;
}

// -----------------------------------------------------------------------------
// Spectral radius
// -----------------------------------------------------------------------------
//
// rho(A) = max_i |lambda_i|
//

template <std::size_t N, typename T>
    requires std::floating_point<T>
[[nodiscard]] constexpr T spectral_radius(
    const Eigenvalues<N, T>& eigenvalues
) noexcept {
    T radius{};

    for (std::size_t i = 0; i < N; ++i) {
        const T value = hypot_value(eigenvalues[i].real, eigenvalues[i].imag);

        if (value > radius) {
            radius = value;
        }
    }

    return radius;
}

template <MatAnyReadable AMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool spectral_radius(
    const AMat& a,
    mat_value_t<AMat>& radius,
    std::size_t max_schur_iterations = 0,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    radius = T{};

    Eigenvalues<N, T> eigenvalues{};

    if (!eig(a, eigenvalues, max_schur_iterations, tolerance)) {
        return false;
    }

    radius = spectral_radius(eigenvalues);
    return true;
}

template <MatAnyReadable AMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] inline mat_value_t<AMat> spectral_radius(
    const AMat& a,
    std::size_t max_schur_iterations = 0,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    using T = mat_value_t<AMat>;

    T radius{};

    if (!spectral_radius(a, radius, max_schur_iterations, tolerance)) {
        throw std::runtime_error{
            "spectral_radius() failed: eigenvalue computation did not converge."
        };
    }

    return radius;
}

} // namespace simkit