#pragma once

#include "simkit/math/mat.h"

#include <concepts>
#include <cstddef>

namespace simkit::control {

// -----------------------------------------------------------------------------
// Observability matrix
// -----------------------------------------------------------------------------
//
// For y = C x,
//
//     Obsv = [ C
//              C A
//              C A^2
//              ...
//              C A^(N-1) ]
//
// Shape:
//     A    : N x N
//     C    : P x N
//     Obsv : (N*P) x N
//

template <
    MatAnyReadable AMat,
    MatAnyReadable CMat,
    MatAnyWritable OutMat
>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_cols_v<CMat> == mat_rows_v<AMat>) &&
             (mat_rows_v<OutMat> == mat_rows_v<AMat> * mat_rows_v<CMat>) &&
             (mat_cols_v<OutMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<CMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<OutMat>>
constexpr void observability_matrix(
    const AMat& a,
    const CMat& c_matrix,
    OutMat& out
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t P = mat_rows_v<CMat>;

    Mat<P, N, T> block{c_matrix};

    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t r = 0; r < P; ++r) {
            for (std::size_t c = 0; c < N; ++c) {
                out(i * P + r, c) = block(r, c);
            }
        }

        if (i + 1 < N) {
            Mat<P, N, T> next{};
            multiply(block, a, next);
            block = next;
        }
    }
}

template <MatAnyReadable AMat, MatAnyReadable CMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_cols_v<CMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<CMat>>
[[nodiscard]] constexpr auto observability_matrix(
    const AMat& a,
    const CMat& c_matrix
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t P = mat_rows_v<CMat>;

    Mat<N * P, N, T> out{};
    observability_matrix(a, c_matrix, out);
    return out;
}

// Short alias, MATLAB-like.
template <
    MatAnyReadable AMat,
    MatAnyReadable CMat,
    MatAnyWritable OutMat
>
    requires requires(const AMat& a, const CMat& c, OutMat& out) {
        observability_matrix(a, c, out);
    }
constexpr void obsv(
    const AMat& a,
    const CMat& c_matrix,
    OutMat& out
) noexcept {
    observability_matrix(a, c_matrix, out);
}

template <MatAnyReadable AMat, MatAnyReadable CMat>
    requires requires(const AMat& a, const CMat& c) {
        observability_matrix(a, c);
    }
[[nodiscard]] constexpr auto obsv(
    const AMat& a,
    const CMat& c_matrix
) noexcept {
    return observability_matrix(a, c_matrix);
}

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

static_assert(requires(
    const Mat<2, 2, double>& A,
    const Mat<1, 2, double>& C,
    Mat<2, 2, double>& Obsv
) {
    { observability_matrix(A, C, Obsv) } -> std::same_as<void>;
    { obsv(A, C, Obsv) } -> std::same_as<void>;
});

static_assert(requires(
    const Mat<2, 2, double>& A,
    const Mat<1, 2, double>& C
) {
    { observability_matrix(A, C) } -> std::same_as<Mat<2, 2, double>>;
    { obsv(A, C) } -> std::same_as<Mat<2, 2, double>>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool observability_double_integrator_static_check() noexcept {
    const Mat<2, 2, T> A{
        T{0}, T{1},
        T{0}, T{0}
    };

    const Mat<1, 2, T> C{
        T{1}, T{0}
    };

    const auto Obsv = observability_matrix(A, C);

    return Obsv(0, 0) == T{1} &&
           Obsv(0, 1) == T{0} &&
           Obsv(1, 0) == T{0} &&
           Obsv(1, 1) == T{1};
}

template <typename BadOut>
concept AcceptsDoubleIntegratorObsvOut = requires(
    const Mat<2, 2, double>& A,
    const Mat<1, 2, double>& C,
    BadOut& out
) {
    observability_matrix(A, C, out);
};

} // namespace detail

static_assert(detail::observability_double_integrator_static_check<double>());

static_assert(detail::AcceptsDoubleIntegratorObsvOut<Mat<2, 2, double>>);
static_assert(!detail::AcceptsDoubleIntegratorObsvOut<Mat<1, 2, double>>);

} // namespace simkit::control