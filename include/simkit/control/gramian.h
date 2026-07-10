#pragma once

#include "simkit/math/mat.h"
#include "simkit/math/lyapunov.h"

#include <concepts>
#include <cstddef>
#include <stdexcept>

namespace simkit::control {

namespace detail {

template <MatAnyWritable M>
    requires (mat_rows_v<M> == mat_cols_v<M>) &&
             std::floating_point<mat_value_t<M>>
constexpr void symmetrize_gramian_in_place(M& m) noexcept {
    using T = mat_value_t<M>;

    constexpr std::size_t N = mat_rows_v<M>;

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = r + 1; c < N; ++c) {
            const T value = T{0.5} * (m(r, c) + m(c, r));
            m(r, c) = value;
            m(c, r) = value;
        }
    }
}

} // namespace detail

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

    detail::symmetrize_gramian_in_place(w);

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

    detail::symmetrize_gramian_in_place(w);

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

    detail::symmetrize_gramian_in_place(w);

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

    detail::symmetrize_gramian_in_place(w);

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
// Static checks
// -----------------------------------------------------------------------------

static_assert(requires(
    const Mat<1, 1, double>& A,
    const Mat<1, 1, double>& B,
    const Mat<1, 1, double>& C,
    Mat<1, 1, double>& W
) {
    { controllability_gramian_continuous(A, B, W) } -> std::same_as<bool>;
    { controllability_gramian_continuous(A, B) } -> std::same_as<Mat<1, 1, double>>;

    { observability_gramian_continuous(A, C, W) } -> std::same_as<bool>;
    { observability_gramian_continuous(A, C) } -> std::same_as<Mat<1, 1, double>>;

    { controllability_gramian_discrete(A, B, W) } -> std::same_as<bool>;
    { controllability_gramian_discrete(A, B) } -> std::same_as<Mat<1, 1, double>>;

    { observability_gramian_discrete(A, C, W) } -> std::same_as<bool>;
    { observability_gramian_discrete(A, C) } -> std::same_as<Mat<1, 1, double>>;

    { controllability_gramian(A, B, W) } -> std::same_as<bool>;
    { controllability_gramian(A, B) } -> std::same_as<Mat<1, 1, double>>;

    { observability_gramian(A, C, W) } -> std::same_as<bool>;
    { observability_gramian(A, C) } -> std::same_as<Mat<1, 1, double>>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool scalar_near(T a, T b, T tolerance) noexcept {
    return abs_value(a - b) <= tolerance;
}

template <typename T>
[[nodiscard]] constexpr bool continuous_gramian_static_check() noexcept {
    // A = -2, B = 3:
    //
    //     A W + W A^T + B B^T = 0
    //     -2W -2W + 9 = 0
    //     W = 9/4
    //
    // A = -2, C = 4:
    //
    //     A^T W + W A + C^T C = 0
    //     -2W -2W + 16 = 0
    //     W = 4

    const Mat<1, 1, T> A{T{-2}};
    const Mat<1, 1, T> B{T{3}};
    const Mat<1, 1, T> C{T{4}};

    Mat<1, 1, T> Wc{};
    Mat<1, 1, T> Wo{};

    if (!controllability_gramian_continuous(A, B, Wc)) {
        return false;
    }

    if (!observability_gramian_continuous(A, C, Wo)) {
        return false;
    }

    constexpr T tol = T{1e-12};

    return scalar_near(Wc(0, 0), T{2.25}, tol) &&
           scalar_near(Wo(0, 0), T{4}, tol);
}

template <typename T>
[[nodiscard]] constexpr bool discrete_gramian_static_check() noexcept {
    // A = 0.5, B = 3:
    //
    //     A W A^T - W + B B^T = 0
    //     0.25W - W + 9 = 0
    //     W = 12
    //
    // A = 0.5, C = 4:
    //
    //     A^T W A - W + C^T C = 0
    //     0.25W - W + 16 = 0
    //     W = 64/3

    const Mat<1, 1, T> A{T{0.5}};
    const Mat<1, 1, T> B{T{3}};
    const Mat<1, 1, T> C{T{4}};

    Mat<1, 1, T> Wc{};
    Mat<1, 1, T> Wo{};

    if (!controllability_gramian_discrete(A, B, Wc)) {
        return false;
    }

    if (!observability_gramian_discrete(A, C, Wo)) {
        return false;
    }

    constexpr T tol = T{1e-12};

    return scalar_near(Wc(0, 0), T{12}, tol) &&
           scalar_near(Wo(0, 0), T{64} / T{3}, tol);
}

template <typename BadW>
concept AcceptsScalarGramianOutput = requires(
    const Mat<1, 1, double>& A,
    const Mat<1, 1, double>& B,
    BadW& W
) {
    controllability_gramian_continuous(A, B, W);
    controllability_gramian_discrete(A, B, W);
};

} // namespace detail

static_assert(detail::continuous_gramian_static_check<double>());
static_assert(detail::discrete_gramian_static_check<double>());

static_assert(detail::AcceptsScalarGramianOutput<Mat<1, 1, double>>);
static_assert(!detail::AcceptsScalarGramianOutput<Mat<2, 1, double>>);

} // namespace simkit::control