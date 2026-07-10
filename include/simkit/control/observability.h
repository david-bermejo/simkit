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

} // namespace simkit::control