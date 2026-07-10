#pragma once

#include "simkit/math/mat.h"

#include <concepts>
#include <cstddef>
#include <stdexcept>

namespace simkit {

// -----------------------------------------------------------------------------
// Continuous Sylvester equation
// -----------------------------------------------------------------------------
//
// Solves:
//
//     A X + X B = C
//
// Shapes:
//
//     A : M x M
//     B : N x N
//     C : M x N
//     X : M x N
//
// Implementation:
//     Direct vectorization into a dense linear system of size (M*N).
//
// Unknown ordering is row-major:
//
//     x_index(r, c) = r * N + c
//

template <
    MatAnyReadable AMat,
    MatAnyReadable BMat,
    MatAnyReadable CMat,
    MatAnyWritable XMat
>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_cols_v<BMat>) &&
             (mat_rows_v<CMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<CMat> == mat_rows_v<BMat>) &&
             (mat_rows_v<XMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<XMat> == mat_rows_v<BMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<CMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<XMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool sylvester_continuous(
    const AMat& a,
    const BMat& b,
    const CMat& c_matrix,
    XMat& x,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t M = mat_rows_v<AMat>;
    constexpr std::size_t N = mat_rows_v<BMat>;
    constexpr std::size_t K = M * N;

    if (!is_finite(a) || !is_finite(b) || !is_finite(c_matrix)) {
        set_zero(x);
        return false;
    }

    Mat<K, K, T> lhs{};
    Vec<K, T> rhs{};
    Vec<K, T> solution{};

    for (std::size_t r = 0; r < M; ++r) {
        for (std::size_t col = 0; col < N; ++col) {
            const std::size_t equation = r * N + col;

            rhs[equation] = c_matrix(r, col);

            // A X contribution:
            //
            //     sum_i A(r,i) X(i,col)
            //
            for (std::size_t i = 0; i < M; ++i) {
                const std::size_t unknown = i * N + col;
                lhs(equation, unknown) += a(r, i);
            }

            // X B contribution:
            //
            //     sum_j X(r,j) B(j,col)
            //
            for (std::size_t j = 0; j < N; ++j) {
                const std::size_t unknown = r * N + j;
                lhs(equation, unknown) += b(j, col);
            }
        }
    }

    if (!linsolve(lhs, rhs, solution, tolerance)) {
        set_zero(x);
        return false;
    }

    for (std::size_t r = 0; r < M; ++r) {
        for (std::size_t col = 0; col < N; ++col) {
            x(r, col) = solution[r * N + col];
        }
    }

    if (!is_finite(x)) {
        set_zero(x);
        return false;
    }

    return true;
}

template <MatAnyReadable AMat, MatAnyReadable BMat, MatAnyReadable CMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_cols_v<BMat>) &&
             (mat_rows_v<CMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<CMat> == mat_rows_v<BMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<CMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] inline auto sylvester_continuous(
    const AMat& a,
    const BMat& b,
    const CMat& c_matrix,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    using T = mat_value_t<AMat>;

    constexpr std::size_t M = mat_rows_v<AMat>;
    constexpr std::size_t N = mat_rows_v<BMat>;

    Mat<M, N, T> x{};

    if (!sylvester_continuous(a, b, c_matrix, x, tolerance)) {
        throw std::runtime_error{
            "sylvester_continuous() failed: Sylvester equation is singular or ill-conditioned."
        };
    }

    return x;
}

// -----------------------------------------------------------------------------
// Continuous Lyapunov equation
// -----------------------------------------------------------------------------
//
// Solves:
//
//     A^T P + P A + Q = 0
//
// through:
//
//     A^T P + P A = -Q
//

template <
    MatAnyReadable AMat,
    MatAnyReadable QMat,
    MatAnyWritable PMat
>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<QMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<QMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<PMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<PMat> == mat_cols_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<QMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<PMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool lyapunov_continuous(
    const AMat& a,
    const QMat& q,
    PMat& p,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    if (!is_finite(a) || !is_finite(q)) {
        set_zero(p);
        return false;
    }

    Mat<N, N, T> a_t{};
    Mat<N, N, T> rhs{};

    transpose(a, a_t);

    for (std::size_t i = 0; i < N * N; ++i) {
        rhs[i] = -q[i];
    }

    if (!sylvester_continuous(a_t, a, rhs, p, tolerance)) {
        set_zero(p);
        return false;
    }

    return is_finite(p);
}

template <MatAnyReadable AMat, MatAnyReadable QMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<QMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<QMat> == mat_cols_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<QMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] inline auto lyapunov_continuous(
    const AMat& a,
    const QMat& q,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    Mat<N, N, T> p{};

    if (!lyapunov_continuous(a, q, p, tolerance)) {
        throw std::runtime_error{
            "lyapunov_continuous() failed: equation is singular or ill-conditioned."
        };
    }

    return p;
}

// -----------------------------------------------------------------------------
// Discrete Lyapunov equation
// -----------------------------------------------------------------------------
//
// Solves:
//
//     A^T P A - P + Q = 0
//
// equivalently:
//
//     A^T P A - P = -Q
//
// This convention matches the discrete-time Lyapunov equation for:
//
//     V(x) = x^T P x
//     x[k+1] = A x[k]
//

template <
    MatAnyReadable AMat,
    MatAnyReadable QMat,
    MatAnyWritable PMat
>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<QMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<QMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<PMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<PMat> == mat_cols_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<QMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<PMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool lyapunov_discrete(
    const AMat& a,
    const QMat& q,
    PMat& p,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t K = N * N;

    if (!is_finite(a) || !is_finite(q)) {
        set_zero(p);
        return false;
    }

    Mat<K, K, T> lhs{};
    Vec<K, T> rhs{};
    Vec<K, T> solution{};

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            const std::size_t equation = r * N + c;

            rhs[equation] = -q(r, c);

            // A^T P A contribution:
            //
            //     (A^T P A)(r,c)
            //       = sum_i sum_j A(i,r) P(i,j) A(j,c)
            //
            for (std::size_t i = 0; i < N; ++i) {
                for (std::size_t j = 0; j < N; ++j) {
                    const std::size_t unknown = i * N + j;
                    lhs(equation, unknown) += a(i, r) * a(j, c);
                }
            }

            // -P contribution.
            lhs(equation, equation) -= T{1};
        }
    }

    if (!linsolve(lhs, rhs, solution, tolerance)) {
        set_zero(p);
        return false;
    }

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            p(r, c) = solution[r * N + c];
        }
    }

    if (!is_finite(p)) {
        set_zero(p);
        return false;
    }

    return true;
}

template <MatAnyReadable AMat, MatAnyReadable QMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<QMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<QMat> == mat_cols_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<QMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] inline auto lyapunov_discrete(
    const AMat& a,
    const QMat& q,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    Mat<N, N, T> p{};

    if (!lyapunov_discrete(a, q, p, tolerance)) {
        throw std::runtime_error{
            "lyapunov_discrete() failed: equation is singular or ill-conditioned."
        };
    }

    return p;
}

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

static_assert(requires(
    const Mat<1, 1, double>& A,
    const Mat<1, 1, double>& B,
    const Mat<1, 1, double>& C,
    Mat<1, 1, double>& X
) {
    { sylvester_continuous(A, B, C, X) } -> std::same_as<bool>;
    { sylvester_continuous(A, B, C) } -> std::same_as<Mat<1, 1, double>>;
});

static_assert(requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 2, double>& Q,
    Mat<2, 2, double>& P
) {
    { lyapunov_continuous(A, Q, P) } -> std::same_as<bool>;
    { lyapunov_continuous(A, Q) } -> std::same_as<Mat<2, 2, double>>;

    { lyapunov_discrete(A, Q, P) } -> std::same_as<bool>;
    { lyapunov_discrete(A, Q) } -> std::same_as<Mat<2, 2, double>>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool scalar_near(T a, T b, T tolerance) noexcept {
    return abs_value(a - b) <= tolerance;
}

template <typename T>
[[nodiscard]] constexpr bool sylvester_continuous_static_check() noexcept {
    const Mat<1, 1, T> A{T{2}};
    const Mat<1, 1, T> B{T{3}};
    const Mat<1, 1, T> C{T{10}};

    Mat<1, 1, T> X{};

    if (!sylvester_continuous(A, B, C, X)) {
        return false;
    }

    return scalar_near(X(0, 0), T{2}, T{1e-12});
}

template <typename T>
[[nodiscard]] constexpr bool lyapunov_continuous_static_check() noexcept {
    // A^T P + P A + Q = 0
    //
    // A = -2, Q = 8:
    //
    //     -2P -2P + 8 = 0
    //     P = 2

    const Mat<1, 1, T> A{T{-2}};
    const Mat<1, 1, T> Q{T{8}};

    Mat<1, 1, T> P{};

    if (!lyapunov_continuous(A, Q, P)) {
        return false;
    }

    return scalar_near(P(0, 0), T{2}, T{1e-12});
}

template <typename T>
[[nodiscard]] constexpr bool lyapunov_discrete_static_check() noexcept {
    // A^T P A - P + Q = 0
    //
    // A = 0.5, Q = 3:
    //
    //     0.25P - P + 3 = 0
    //     P = 4

    const Mat<1, 1, T> A{T{0.5}};
    const Mat<1, 1, T> Q{T{3}};

    Mat<1, 1, T> P{};

    if (!lyapunov_discrete(A, Q, P)) {
        return false;
    }

    return scalar_near(P(0, 0), T{4}, T{1e-12});
}

template <typename BadX>
concept AcceptsSylvesterScalarOutput = requires(
    const Mat<1, 1, double>& A,
    const Mat<1, 1, double>& B,
    const Mat<1, 1, double>& C,
    BadX& X
) {
    sylvester_continuous(A, B, C, X);
};

template <typename BadP>
concept AcceptsLyapunov2Output = requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 2, double>& Q,
    BadP& P
) {
    lyapunov_continuous(A, Q, P);
    lyapunov_discrete(A, Q, P);
};

} // namespace detail

static_assert(detail::sylvester_continuous_static_check<double>());
static_assert(detail::lyapunov_continuous_static_check<double>());
static_assert(detail::lyapunov_discrete_static_check<double>());

static_assert(detail::AcceptsSylvesterScalarOutput<Mat<1, 1, double>>);
static_assert(!detail::AcceptsSylvesterScalarOutput<Mat<2, 1, double>>);

static_assert(detail::AcceptsLyapunov2Output<Mat<2, 2, double>>);
static_assert(!detail::AcceptsLyapunov2Output<Mat<2, 1, double>>);

} // namespace simkit