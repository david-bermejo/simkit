#pragma once

#include "simkit/math/mat.h"

#include <concepts>
#include <cstddef>

namespace simkit::control {

// -----------------------------------------------------------------------------
// Controllability matrix
// -----------------------------------------------------------------------------
//
// For x_dot = A x + B u, or x[k+1] = A x[k] + B u[k],
//
//     Ctrb = [ B  A B  A^2 B  ...  A^(N-1) B ]
//
// Shape:
//     A    : N x N
//     B    : N x M
//     Ctrb : N x (N*M)
//

template <
    MatAnyReadable AMat,
    MatAnyReadable BMat,
    MatAnyWritable OutMat
>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_rows_v<AMat>) &&
             (mat_rows_v<OutMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<OutMat> == mat_rows_v<AMat> * mat_cols_v<BMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<OutMat>>
constexpr void controllability_matrix(
    const AMat& a,
    const BMat& b,
    OutMat& out
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;

    Mat<N, M, T> block{b};

    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t r = 0; r < N; ++r) {
            for (std::size_t c = 0; c < M; ++c) {
                out(r, i * M + c) = block(r, c);
            }
        }

        if (i + 1 < N) {
            Mat<N, M, T> next{};
            multiply(a, block, next);
            block = next;
        }
    }
}

template <MatAnyReadable AMat, MatAnyReadable BMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>>
[[nodiscard]] constexpr auto controllability_matrix(
    const AMat& a,
    const BMat& b
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;

    Mat<N, N * M, T> out{};
    controllability_matrix(a, b, out);
    return out;
}

// Short alias, MATLAB-like.
template <
    MatAnyReadable AMat,
    MatAnyReadable BMat,
    MatAnyWritable OutMat
>
    requires requires(const AMat& a, const BMat& b, OutMat& out) {
        controllability_matrix(a, b, out);
    }
constexpr void ctrb(
    const AMat& a,
    const BMat& b,
    OutMat& out
) noexcept {
    controllability_matrix(a, b, out);
}

template <MatAnyReadable AMat, MatAnyReadable BMat>
    requires requires(const AMat& a, const BMat& b) {
        controllability_matrix(a, b);
    }
[[nodiscard]] constexpr auto ctrb(
    const AMat& a,
    const BMat& b
) noexcept {
    return controllability_matrix(a, b);
}

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

static_assert(requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 1, double>& B,
    Mat<2, 2, double>& Ctrb
) {
    { controllability_matrix(A, B, Ctrb) } -> std::same_as<void>;
    { ctrb(A, B, Ctrb) } -> std::same_as<void>;
});

static_assert(requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 1, double>& B
) {
    { controllability_matrix(A, B) } -> std::same_as<Mat<2, 2, double>>;
    { ctrb(A, B) } -> std::same_as<Mat<2, 2, double>>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool controllability_double_integrator_static_check() noexcept {
    const Mat<2, 2, T> A{
        T{0}, T{1},
        T{0}, T{0}
    };

    const Mat<2, 1, T> B{
        T{0},
        T{1}
    };

    const auto Ctrb = controllability_matrix(A, B);

    return Ctrb(0, 0) == T{0} &&
           Ctrb(1, 0) == T{1} &&
           Ctrb(0, 1) == T{1} &&
           Ctrb(1, 1) == T{0};
}

template <typename BadOut>
concept AcceptsDoubleIntegratorCtrbOut = requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 1, double>& B,
    BadOut& out
) {
    controllability_matrix(A, B, out);
};

} // namespace detail

static_assert(detail::controllability_double_integrator_static_check<double>());

static_assert(detail::AcceptsDoubleIntegratorCtrbOut<Mat<2, 2, double>>);
static_assert(!detail::AcceptsDoubleIntegratorCtrbOut<Mat<2, 1, double>>);

} // namespace simkit::control