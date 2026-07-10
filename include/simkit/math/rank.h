#pragma once

#include "simkit/math/mat.h"
#include "simkit/math/schur.h"

#include <concepts>
#include <cstddef>

namespace simkit {

// -----------------------------------------------------------------------------
// Matrix rank
// -----------------------------------------------------------------------------
//
// Computes the numerical rank through Gaussian elimination with partial pivoting.
// This is not as robust as SVD, but is simple, constexpr-friendly, allocation-free
// and good enough for small/medium fixed-size control matrices.
//

namespace detail {

template <MatAnyWritable M>
constexpr void analysis_swap_rows(
    M& m,
    std::size_t row_a,
    std::size_t row_b
) noexcept {
    if (row_a == row_b) {
        return;
    }

    using T = mat_value_t<M>;
    constexpr std::size_t Cols = mat_cols_v<M>;

    for (std::size_t c = 0; c < Cols; ++c) {
        const T tmp = m(row_a, c);
        m(row_a, c) = m(row_b, c);
        m(row_b, c) = tmp;
    }
}

} // namespace detail

template <MatAnyReadable M>
    requires std::floating_point<mat_value_t<M>>
[[nodiscard]] constexpr std::size_t rank(
    const M& m,
    mat_value_t<M> tolerance = default_tolerance<mat_value_t<M>>() * mat_value_t<M>{100}
) noexcept {
    using T = mat_value_t<M>;

    constexpr std::size_t Rows = mat_rows_v<M>;
    constexpr std::size_t Cols = mat_cols_v<M>;

    if (!is_finite(m)) {
        return 0;
    }

    Mat<Rows, Cols, T> a{m};

    const T scale = simkit::detail::max_abs_entry(a);

    if (scale <= T{}) {
        return 0;
    }

    const T threshold = tolerance * (scale > T{1} ? scale : T{1});

    std::size_t rnk = 0;

    for (std::size_t c = 0; c < Cols && rnk < Rows; ++c) {
        std::size_t pivot = rnk;
        T pivot_abs = abs_value(a(rnk, c));

        for (std::size_t r = rnk + 1; r < Rows; ++r) {
            const T candidate_abs = abs_value(a(r, c));

            if (candidate_abs > pivot_abs) {
                pivot = r;
                pivot_abs = candidate_abs;
            }
        }

        if (pivot_abs <= threshold) {
            continue;
        }

        detail::analysis_swap_rows(a, rnk, pivot);

        const T pivot_value = a(rnk, c);

        for (std::size_t r = rnk + 1; r < Rows; ++r) {
            const T factor = a(r, c) / pivot_value;
            a(r, c) = T{};

            for (std::size_t cc = c + 1; cc < Cols; ++cc) {
                a(r, cc) -= factor * a(rnk, cc);
            }
        }

        ++rnk;
    }

    return rnk;
}

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

static_assert(requires(
    const Mat<3, 3, double>& M
) {
    { rank(M) } -> std::same_as<std::size_t>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool rank_static_check() noexcept {
    const Mat<3, 3, T> full_rank{
        T{1}, T{0}, T{0},
        T{0}, T{2}, T{0},
        T{0}, T{0}, T{3}
    };

    const Mat<3, 3, T> rank_two{
        T{1}, T{2}, T{3},
        T{2}, T{4}, T{6},
        T{0}, T{1}, T{0}
    };

    const Mat<3, 3, T> zero{};

    return rank(full_rank) == 3 &&
           rank(rank_two) == 2 &&
           rank(zero) == 0;
}

} // namespace detail

static_assert(detail::rank_static_check<double>());

} // namespace simkit