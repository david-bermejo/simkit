#pragma once

#include "simkit/math/mat.h"
#include "simkit/math/lyapunov.h"
#include "simkit/control/concepts.h"
#include "simkit/control/state_space.h"

#include <concepts>
#include <cstddef>
#include <stdexcept>

namespace simkit::control {

// -----------------------------------------------------------------------------
// Continuous controllability Gramian
// -----------------------------------------------------------------------------
//
// For:
//
//     x_dot = A x + B u
//
// the infinite-horizon controllability Gramian satisfies:
//
//     A Wc + Wc A^T + B B^T = 0
//
// This requires A to be Hurwitz for a finite positive semidefinite Gramian.
//

template <typename AMat, typename BMat, typename WMat>
    requires ControllabilityGramianOutput<AMat, BMat, WMat>
[[nodiscard]] constexpr bool controllability_gramian_continuous(
    const AMat& a,
    const BMat& b,
    WMat& w,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;

    if (!is_finite(a) || !is_finite(b)) {
        set_zero(w);
        return false;
    }

    Mat<M, N, T> b_t{};
    Mat<N, N, T> q{};
    Mat<N, N, T> a_t{};

    transpose(b, b_t);
    multiply(b, b_t, q); // Q = B B^T

    transpose(a, a_t);

    // lyapunov_continuous(F, Q, P) solves:
    //
    //     F^T P + P F + Q = 0
    //
    // To solve A W + W A^T + B B^T = 0, use F = A^T.
    if (!lyapunov_continuous(a_t, q, w, tolerance)) {
        set_zero(w);
        return false;
    }

    symmetrize(w);

    return is_finite(w);
}

template <MatAnyReadable AMat, MatAnyReadable BMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] inline auto controllability_gramian_continuous(
    const AMat& a,
    const BMat& b,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    Mat<N, N, T> w{};

    if (!controllability_gramian_continuous(a, b, w, tolerance)) {
        throw std::runtime_error{
            "controllability_gramian_continuous() failed: Lyapunov equation is singular or ill-conditioned."
        };
    }

    return w;
}

// -----------------------------------------------------------------------------
// Continuous observability Gramian
// -----------------------------------------------------------------------------
//
// For:
//
//     x_dot = A x
//     y     = C x
//
// the infinite-horizon observability Gramian satisfies:
//
//     A^T Wo + Wo A + C^T C = 0
//
// This requires A to be Hurwitz for a finite positive semidefinite Gramian.
//

template <typename AMat, typename CMat, typename WMat>
    requires ObservabilityGramianOutput<AMat, CMat, WMat>
[[nodiscard]] constexpr bool observability_gramian_continuous(
    const AMat& a,
    const CMat& c_matrix,
    WMat& w,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t P = mat_rows_v<CMat>;

    if (!is_finite(a) || !is_finite(c_matrix)) {
        set_zero(w);
        return false;
    }

    Mat<N, P, T> c_t{};
    Mat<N, N, T> q{};

    transpose(c_matrix, c_t);
    multiply(c_t, c_matrix, q); // Q = C^T C

    if (!lyapunov_continuous(a, q, w, tolerance)) {
        set_zero(w);
        return false;
    }

    symmetrize(w);

    return is_finite(w);
}

template <MatAnyReadable AMat, MatAnyReadable CMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_cols_v<CMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<CMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] inline auto observability_gramian_continuous(
    const AMat& a,
    const CMat& c_matrix,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    Mat<N, N, T> w{};

    if (!observability_gramian_continuous(a, c_matrix, w, tolerance)) {
        throw std::runtime_error{
            "observability_gramian_continuous() failed: Lyapunov equation is singular or ill-conditioned."
        };
    }

    return w;
}

// -----------------------------------------------------------------------------
// Discrete controllability Gramian
// -----------------------------------------------------------------------------
//
// For:
//
//     x[k+1] = A x[k] + B u[k]
//
// the infinite-horizon controllability Gramian satisfies:
//
//     A Wc A^T - Wc + B B^T = 0
//
// This requires A to be Schur-stable for a finite positive semidefinite Gramian.
//

template <
    MatAnyReadable AMat,
    MatAnyReadable BMat,
    MatAnyWritable WMat
>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_rows_v<AMat>) &&
             (mat_rows_v<WMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<WMat> == mat_cols_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<WMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool controllability_gramian_discrete(
    const AMat& a,
    const BMat& b,
    WMat& w,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;

    if (!is_finite(a) || !is_finite(b)) {
        set_zero(w);
        return false;
    }

    Mat<M, N, T> b_t{};
    Mat<N, N, T> q{};
    Mat<N, N, T> a_t{};

    transpose(b, b_t);
    multiply(b, b_t, q); // Q = B B^T

    transpose(a, a_t);

    // lyapunov_discrete(F, Q, P) solves:
    //
    //     F^T P F - P + Q = 0
    //
    // To solve A W A^T - W + B B^T = 0, use F = A^T.
    if (!lyapunov_discrete(a_t, q, w, tolerance)) {
        set_zero(w);
        return false;
    }

    symmetrize(w);

    return is_finite(w);
}

template <MatAnyReadable AMat, MatAnyReadable BMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] inline auto controllability_gramian_discrete(
    const AMat& a,
    const BMat& b,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    Mat<N, N, T> w{};

    if (!controllability_gramian_discrete(a, b, w, tolerance)) {
        throw std::runtime_error{
            "controllability_gramian_discrete() failed: Lyapunov equation is singular or ill-conditioned."
        };
    }

    return w;
}

// -----------------------------------------------------------------------------
// Discrete observability Gramian
// -----------------------------------------------------------------------------
//
// For:
//
//     x[k+1] = A x[k]
//     y[k]   = C x[k]
//
// the infinite-horizon observability Gramian satisfies:
//
//     A^T Wo A - Wo + C^T C = 0
//
// This requires A to be Schur-stable for a finite positive semidefinite Gramian.
//

template <
    MatAnyReadable AMat,
    MatAnyReadable CMat,
    MatAnyWritable WMat
>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_cols_v<CMat> == mat_rows_v<AMat>) &&
             (mat_rows_v<WMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<WMat> == mat_cols_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<CMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<WMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool observability_gramian_discrete(
    const AMat& a,
    const CMat& c_matrix,
    WMat& w,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t P = mat_rows_v<CMat>;

    if (!is_finite(a) || !is_finite(c_matrix)) {
        set_zero(w);
        return false;
    }

    Mat<N, P, T> c_t{};
    Mat<N, N, T> q{};

    transpose(c_matrix, c_t);
    multiply(c_t, c_matrix, q); // Q = C^T C

    if (!lyapunov_discrete(a, q, w, tolerance)) {
        set_zero(w);
        return false;
    }

    symmetrize(w);

    return is_finite(w);
}

template <MatAnyReadable AMat, MatAnyReadable CMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_cols_v<CMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<CMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] inline auto observability_gramian_discrete(
    const AMat& a,
    const CMat& c_matrix,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    Mat<N, N, T> w{};

    if (!observability_gramian_discrete(a, c_matrix, w, tolerance)) {
        throw std::runtime_error{
            "observability_gramian_discrete() failed: Lyapunov equation is singular or ill-conditioned."
        };
    }

    return w;
}

// -----------------------------------------------------------------------------
// Short aliases: continuous-time by convention
// -----------------------------------------------------------------------------

template <
    MatAnyReadable AMat,
    MatAnyReadable BMat,
    MatAnyWritable WMat
>
    requires requires(
        const AMat& a,
        const BMat& b,
        WMat& w,
        mat_value_t<AMat> tolerance
    ) {
        controllability_gramian_continuous(a, b, w, tolerance);
    }
[[nodiscard]] constexpr bool controllability_gramian(
    const AMat& a,
    const BMat& b,
    WMat& w,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    return controllability_gramian_continuous(a, b, w, tolerance);
}

template <MatAnyReadable AMat, MatAnyReadable BMat>
    requires requires(
        const AMat& a,
        const BMat& b,
        mat_value_t<AMat> tolerance
    ) {
        controllability_gramian_continuous(a, b, tolerance);
    }
[[nodiscard]] inline auto controllability_gramian(
    const AMat& a,
    const BMat& b,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    return controllability_gramian_continuous(a, b, tolerance);
}

template <
    MatAnyReadable AMat,
    MatAnyReadable CMat,
    MatAnyWritable WMat
>
    requires requires(
        const AMat& a,
        const CMat& c,
        WMat& w,
        mat_value_t<AMat> tolerance
    ) {
        observability_gramian_continuous(a, c, w, tolerance);
    }
[[nodiscard]] constexpr bool observability_gramian(
    const AMat& a,
    const CMat& c_matrix,
    WMat& w,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    return observability_gramian_continuous(a, c_matrix, w, tolerance);
}

template <MatAnyReadable AMat, MatAnyReadable CMat>
    requires requires(
        const AMat& a,
        const CMat& c,
        mat_value_t<AMat> tolerance
    ) {
        observability_gramian_continuous(a, c, tolerance);
    }
[[nodiscard]] inline auto observability_gramian(
    const AMat& a,
    const CMat& c_matrix,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    return observability_gramian_continuous(a, c_matrix, tolerance);
}

// -----------------------------------------------------------------------------
// State-space overloads
// -----------------------------------------------------------------------------

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename WMat
>
    requires ControllabilityGramianOutput<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        WMat
    >
[[nodiscard]] constexpr bool controllability_gramian_continuous(
    const StateSpaceContinuous<States, Inputs, Outputs, T>& sys,
    WMat& w,
    T tolerance = default_tolerance<T>() * T{100}
) noexcept {
    return controllability_gramian_continuous(sys.a, sys.b, w, tolerance);
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T
>
[[nodiscard]] inline auto controllability_gramian_continuous(
    const StateSpaceContinuous<States, Inputs, Outputs, T>& sys,
    T tolerance = default_tolerance<T>() * T{100}
) {
    return controllability_gramian_continuous(sys.a, sys.b, tolerance);
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename WMat
>
    requires ObservabilityGramianOutput<
        Mat<States, States, T>,
        Mat<Outputs, States, T>,
        WMat
    >
[[nodiscard]] constexpr bool observability_gramian_continuous(
    const StateSpaceContinuous<States, Inputs, Outputs, T>& sys,
    WMat& w,
    T tolerance = default_tolerance<T>() * T{100}
) noexcept {
    return observability_gramian_continuous(sys.a, sys.c, w, tolerance);
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T
>
[[nodiscard]] inline auto observability_gramian_continuous(
    const StateSpaceContinuous<States, Inputs, Outputs, T>& sys,
    T tolerance = default_tolerance<T>() * T{100}
) {
    return observability_gramian_continuous(sys.a, sys.c, tolerance);
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename WMat
>
    requires ControllabilityGramianOutput<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        WMat
    >
[[nodiscard]] constexpr bool controllability_gramian_discrete(
    const StateSpaceDiscrete<States, Inputs, Outputs, T>& sys,
    WMat& w,
    T tolerance = default_tolerance<T>() * T{100}
) noexcept {
    return controllability_gramian_discrete(sys.a, sys.b, w, tolerance);
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T
>
[[nodiscard]] inline auto controllability_gramian_discrete(
    const StateSpaceDiscrete<States, Inputs, Outputs, T>& sys,
    T tolerance = default_tolerance<T>() * T{100}
) {
    return controllability_gramian_discrete(sys.a, sys.b, tolerance);
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename WMat
>
    requires ObservabilityGramianOutput<
        Mat<States, States, T>,
        Mat<Outputs, States, T>,
        WMat
    >
[[nodiscard]] constexpr bool observability_gramian_discrete(
    const StateSpaceDiscrete<States, Inputs, Outputs, T>& sys,
    WMat& w,
    T tolerance = default_tolerance<T>() * T{100}
) noexcept {
    return observability_gramian_discrete(sys.a, sys.c, w, tolerance);
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T
>
[[nodiscard]] inline auto observability_gramian_discrete(
    const StateSpaceDiscrete<States, Inputs, Outputs, T>& sys,
    T tolerance = default_tolerance<T>() * T{100}
) {
    return observability_gramian_discrete(sys.a, sys.c, tolerance);
}

} // namespace simkit::control