#pragma once

#include "vec.h"
#include "mat.h"
#include "numeric.h"
#include "schur.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace simkit {

// -----------------------------------------------------------------------------
// Ordered real Schur decomposition: stable block ordering
// -----------------------------------------------------------------------------
//
// Reorders an existing real Schur decomposition A = Q*T*Q^T so that all
// diagonal Schur blocks with negative real part appear first. T remains real
// quasi-upper-triangular and Q is updated consistently.
//
// This is the piece needed by continuous-time LQR/CARE through the Hamiltonian
// stable invariant subspace.
//
// Notes:
// - No dynamic allocation.
// - Adjacent block swaps are done through a small Sylvester equation.
// - Supports 1x1 real blocks and 2x2 real complex-conjugate blocks.
// - Reordering becomes ill-conditioned when stable/unstable eigenvalues are
//   nearly coincident; in that case the function returns false.

namespace detail {

template <std::size_t N, typename T>
[[nodiscard]] constexpr T schur_block_threshold(
    const Mat<N, N, T>& t,
    std::size_t first,
    T tolerance,
    T scale
) noexcept {
    if (first + 1 >= N) {
        return tolerance * (abs_value(t(first, first)) + scale);
    }

    return tolerance * (
        abs_value(t(first, first)) +
        abs_value(t(first + 1, first + 1)) +
        scale
    );
}

template <std::size_t N, typename T>
[[nodiscard]] constexpr std::size_t schur_block_size_at(
    const Mat<N, N, T>& t,
    std::size_t first,
    T tolerance,
    T scale
) noexcept {
    if (first + 1 >= N) {
        return 1;
    }

    const T threshold = schur_block_threshold(t, first, tolerance, scale);
    return abs_value(t(first + 1, first)) > threshold ? 2 : 1;
}

template <std::size_t N, typename T>
[[nodiscard]] constexpr std::size_t schur_previous_block_start(
    const Mat<N, N, T>& t,
    std::size_t first,
    T tolerance,
    T scale
) noexcept {
    if (first == 0) {
        return 0;
    }

    if (first >= 2) {
        const T threshold = schur_block_threshold(t, first - 2, tolerance, scale);

        if (abs_value(t(first - 1, first - 2)) > threshold) {
            return first - 2;
        }
    }

    return first - 1;
}

template <std::size_t N, typename T>
[[nodiscard]] constexpr T schur_block_real_part(
    const Mat<N, N, T>& t,
    std::size_t first,
    std::size_t block_size
) noexcept {
    if (block_size == 1) {
        return t(first, first);
    }

    return T{0.5} * (t(first, first) + t(first + 1, first + 1));
}

template <std::size_t N, typename T>
[[nodiscard]] constexpr T schur_block_norm_1_or_2(
    const Mat<N, N, T>& t,
    std::size_t first,
    std::size_t block_size
) noexcept {
    T out{};

    for (std::size_t r = 0; r < block_size; ++r) {
        for (std::size_t c = 0; c < block_size; ++c) {
            out += abs_value(t(first + r, first + c));
        }
    }

    return out;
}

template <std::size_t N, typename T>
[[nodiscard]] constexpr int schur_stable_classification(
    const Mat<N, N, T>& t,
    std::size_t first,
    std::size_t block_size,
    T tolerance,
    T scale
) noexcept {
    const T real_part = schur_block_real_part(t, first, block_size);
    const T block_scale = schur_block_norm_1_or_2(t, first, block_size);
    const T threshold = tolerance * ((block_scale > scale) ? block_scale : scale);

    if (real_part < -threshold) {
        return -1; // stable
    }

    if (real_part > threshold) {
        return 1; // unstable
    }

    return 0; // too close to the imaginary axis
}

template <std::size_t N, typename T, std::size_t P, std::size_t Q>
[[nodiscard]] constexpr bool schur_solve_swap_sylvester(
    const Mat<N, N, T>& t,
    std::size_t first,
    Mat<P, Q, T>& x,
    T tolerance
) noexcept {
    constexpr std::size_t Unknowns = P * Q;

    Mat<Unknowns, Unknowns, T> lhs{};
    Vec<Unknowns, T> rhs{};
    Vec<Unknowns, T> sol{};

    // Blocks:
    //     [ A  B ]
    //     [ 0  C ]
    //
    // The invariant subspace of C is span([X; I]), where
    //
    //     A X - X C = -B.

    for (std::size_t i = 0; i < P; ++i) {
        for (std::size_t j = 0; j < Q; ++j) {
            const std::size_t eq = i * Q + j;
            rhs[eq] = -t(first + i, first + P + j);

            for (std::size_t k = 0; k < P; ++k) {
                const std::size_t col = k * Q + j;
                lhs(eq, col) += t(first + i, first + k);
            }

            for (std::size_t l = 0; l < Q; ++l) {
                const std::size_t col = i * Q + l;
                lhs(eq, col) -= t(first + P + l, first + P + j);
            }
        }
    }

    if (!linsolve(lhs, rhs, sol, tolerance)) {
        set_zero(x);
        return false;
    }

    for (std::size_t i = 0; i < P; ++i) {
        for (std::size_t j = 0; j < Q; ++j) {
            x(i, j) = sol[i * Q + j];
        }
    }

    return true;
}

template <typename T>
[[nodiscard]] constexpr bool schur_add_orthonormal_column_4(
    std::array<T, 16>& u,
    std::size_t rows,
    std::size_t& cols,
    const std::array<T, 4>& candidate,
    T tolerance
) noexcept {
    std::array<T, 4> w{};

    for (std::size_t r = 0; r < rows; ++r) {
        w[r] = candidate[r];
    }

    // Modified Gram-Schmidt with one re-orthogonalization pass. For m <= 4 this
    // is cheap and materially improves robustness when X is moderately large.
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t c = 0; c < cols; ++c) {
            T dot{};

            for (std::size_t r = 0; r < rows; ++r) {
                dot += u[r * 4 + c] * w[r];
            }

            for (std::size_t r = 0; r < rows; ++r) {
                w[r] -= dot * u[r * 4 + c];
            }
        }
    }

    T norm2{};

    for (std::size_t r = 0; r < rows; ++r) {
        norm2 += w[r] * w[r];
    }

    if (norm2 <= tolerance * tolerance) {
        return false;
    }

    const T inv_norm = T{1} / sqrt_value(norm2);

    for (std::size_t r = 0; r < rows; ++r) {
        u[r * 4 + cols] = w[r] * inv_norm;
    }

    ++cols;
    return true;
}

template <std::size_t P, std::size_t Q, typename T>
[[nodiscard]] constexpr bool schur_build_swap_basis_4(
    const Mat<P, Q, T>& x,
    std::array<T, 16>& u,
    T tolerance
) noexcept {
    constexpr std::size_t M = P + Q;

    for (std::size_t i = 0; i < 16; ++i) {
        u[i] = T{};
    }

    std::size_t cols{};

    // First Q columns span [X; I], i.e. the invariant subspace of the lower
    // block C that must be moved before A.
    for (std::size_t j = 0; j < Q; ++j) {
        std::array<T, 4> candidate{};

        for (std::size_t r = 0; r < P; ++r) {
            candidate[r] = x(r, j);
        }

        for (std::size_t r = 0; r < Q; ++r) {
            candidate[P + r] = (r == j) ? T{1} : T{};
        }

        if (!schur_add_orthonormal_column_4(u, M, cols, candidate, tolerance)) {
            return false;
        }
    }

    // Complete the basis with canonical vectors.
    for (std::size_t e = 0; e < M && cols < M; ++e) {
        std::array<T, 4> candidate{};
        candidate[e] = T{1};
        (void)schur_add_orthonormal_column_4(u, M, cols, candidate, tolerance);
    }

    return cols == M;
}

template <std::size_t N, typename T>
constexpr void schur_apply_local_similarity_4(
    Mat<N, N, T>& t,
    Mat<N, N, T>& q,
    std::size_t first,
    std::size_t size,
    const std::array<T, 16>& u
) noexcept {
    std::array<T, 4 * N> row_buffer{};
    std::array<T, 4 * N> col_buffer{};

    // t <- U^T * t, only on local rows.
    for (std::size_t r = 0; r < size; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            T sum{};

            for (std::size_t k = 0; k < size; ++k) {
                sum += u[k * 4 + r] * t(first + k, c);
            }

            row_buffer[r * N + c] = sum;
        }
    }

    for (std::size_t r = 0; r < size; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            t(first + r, c) = row_buffer[r * N + c];
        }
    }

    // t <- t * U, only on local columns.
    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < size; ++c) {
            T sum{};

            for (std::size_t k = 0; k < size; ++k) {
                sum += t(r, first + k) * u[k * 4 + c];
            }

            col_buffer[r * 4 + c] = sum;
        }
    }

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < size; ++c) {
            t(r, first + c) = col_buffer[r * 4 + c];
        }
    }

    // q <- q * U, only on local columns.
    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < size; ++c) {
            T sum{};

            for (std::size_t k = 0; k < size; ++k) {
                sum += q(r, first + k) * u[k * 4 + c];
            }

            col_buffer[r * 4 + c] = sum;
        }
    }

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < size; ++c) {
            q(r, first + c) = col_buffer[r * 4 + c];
        }
    }
}

template <std::size_t N, typename T>
constexpr void schur_cleanup_after_block_swap(
    Mat<N, N, T>& t,
    std::size_t first,
    std::size_t left_size,
    std::size_t right_size,
    T tolerance,
    T scale
) noexcept {
    const std::size_t size = left_size + right_size;

    for (std::size_t r = 0; r < size; ++r) {
        for (std::size_t c = 0; c < r; ++c) {
            bool allowed = false;

            if (left_size == 2 && r == 1 && c == 0) {
                allowed = true;
            }

            if (right_size == 2 && r == left_size + 1 && c == left_size) {
                allowed = true;
            }

            if (!allowed || abs_value(t(first + r, first + c)) <= tolerance * scale) {
                if (!allowed) {
                    t(first + r, first + c) = T{};
                } else if (abs_value(t(first + r, first + c)) <= tolerance * scale) {
                    t(first + r, first + c) = T{};
                }
            }
        }
    }

    // Also aggressively remove far-subdiagonal numerical dust globally.
    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c + 1 < r; ++c) {
            if (abs_value(t(r, c)) <= tolerance * scale * T{100}) {
                t(r, c) = T{};
            }
        }
    }
}

template <std::size_t N, typename T, std::size_t P, std::size_t Q>
[[nodiscard]] constexpr bool schur_swap_adjacent_blocks_impl(
    Mat<N, N, T>& t,
    Mat<N, N, T>& q,
    std::size_t first,
    T tolerance,
    T scale
) noexcept {
    Mat<P, Q, T> x{};

    if (!schur_solve_swap_sylvester<N, T, P, Q>(t, first, x, tolerance)) {
        return false;
    }

    std::array<T, 16> u{};

    const T basis_tolerance = tolerance * T{100};

    if (!schur_build_swap_basis_4<P, Q, T>(x, u, basis_tolerance)) {
        return false;
    }

    schur_apply_local_similarity_4(t, q, first, P + Q, u);
    schur_cleanup_after_block_swap(t, first, Q, P, tolerance, scale);

    return true;
}

template <std::size_t N, typename T>
[[nodiscard]] constexpr bool schur_swap_adjacent_blocks(
    Mat<N, N, T>& t,
    Mat<N, N, T>& q,
    std::size_t first,
    std::size_t first_size,
    std::size_t second_size,
    T tolerance,
    T scale
) noexcept {
    if (first_size == 1 && second_size == 1) {
        return schur_swap_adjacent_blocks_impl<N, T, 1, 1>(t, q, first, tolerance, scale);
    }

    if (first_size == 1 && second_size == 2) {
        return schur_swap_adjacent_blocks_impl<N, T, 1, 2>(t, q, first, tolerance, scale);
    }

    if (first_size == 2 && second_size == 1) {
        return schur_swap_adjacent_blocks_impl<N, T, 2, 1>(t, q, first, tolerance, scale);
    }

    if (first_size == 2 && second_size == 2) {
        return schur_swap_adjacent_blocks_impl<N, T, 2, 2>(t, q, first, tolerance, scale);
    }

    return false;
}

} // namespace detail

template <MatAnyWritable QMat, MatAnyWritable TMat>
    requires SameMatShape<QMat, TMat> &&
             SameMatScalar<QMat, TMat> &&
             (mat_rows_v<TMat> == mat_cols_v<TMat>) &&
             std::floating_point<mat_value_t<TMat>>
[[nodiscard]] constexpr bool ordschur_stable(
    QMat& q,
    TMat& t,
    std::size_t& stable_size,
    mat_value_t<TMat> tolerance = default_tolerance<mat_value_t<TMat>>() * mat_value_t<TMat>{100}
) noexcept {
    using T = mat_value_t<TMat>;

    constexpr std::size_t N = mat_rows_v<TMat>;

    stable_size = 0;

    if (!is_finite(q) || !is_finite(t)) {
        return false;
    }

    if constexpr (N == 1) {
        const T scale = (abs_value(t(0, 0)) > T{1}) ? abs_value(t(0, 0)) : T{1};
        const int cls = detail::schur_stable_classification(t, 0, 1, tolerance, scale);

        if (cls == 0) {
            return false;
        }

        stable_size = (cls < 0) ? 1 : 0;
        return true;
    } else {
        const T input_scale = detail::max_abs_entry(t);
        const T scale = (input_scale > T{1}) ? input_scale : T{1};

        std::size_t scan = 0;

        while (scan < N) {
            const std::size_t block_size = detail::schur_block_size_at(t, scan, tolerance, scale);
            const int cls = detail::schur_stable_classification(t, scan, block_size, tolerance, scale);

            if (cls == 0) {
                return false;
            }

            if (cls < 0) {
                std::size_t current = scan;

                while (current > stable_size) {
                    const std::size_t previous = detail::schur_previous_block_start(t, current, tolerance, scale);
                    const std::size_t previous_size = current - previous;

                    if (!detail::schur_swap_adjacent_blocks(
                            t,
                            q,
                            previous,
                            previous_size,
                            block_size,
                            tolerance,
                            scale
                        )) {
                        return false;
                    }

                    current = previous;
                }

                stable_size += block_size;
                scan = stable_size;
            } else {
                scan += block_size;
            }
        }

        return true;
    }
}

template <MatAnyReadable A, MatAnyWritable QMat, MatAnyWritable TMat>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             SameMatShape<A, QMat> &&
             SameMatShape<A, TMat> &&
             SameMatScalar<A, QMat> &&
             SameMatScalar<A, TMat> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool ordered_real_schur_stable(
    const A& a,
    QMat& q,
    TMat& t,
    std::size_t& stable_size,
    std::size_t max_iterations = 0,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>() * mat_value_t<A>{100}
) noexcept {
    if (!real_schur(a, q, t, max_iterations, tolerance)) {
        stable_size = 0;
        return false;
    }

    return ordschur_stable(q, t, stable_size, tolerance);
}

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool ordschur_stable_diagonal_static_check() noexcept {
    Mat<2, 2, T> Q{
        T{1}, T{0},
        T{0}, T{1}
    };

    Mat<2, 2, T> S{
        T{ 2}, T{0},
        T{ 0}, T{-1}
    };

    std::size_t stable_size{};

    if (!ordschur_stable(Q, S, stable_size)) {
        return false;
    }

    constexpr T tol = T{1e-10};

    return
        stable_size == 1 &&

        // Stable eigenvalue should now be first.
        S(0, 0) < T{} &&
        S(1, 1) > T{} &&

        scalar_near(S(0, 0), T{-1}, tol) &&
        scalar_near(S(1, 1), T{ 2}, tol) &&

        // Still quasi-upper-triangular.
        scalar_near(S(1, 0), T{0}, tol) &&

        // Q should remain finite/orthogonal enough for this trivial case.
        is_finite(Q) &&
        is_finite(S);
}

template <typename T>
[[nodiscard]] constexpr bool ordered_real_schur_stable_static_check() noexcept {
    const Mat<3, 3, T> A{
        T{ 3}, T{0}, T{0},
        T{ 0}, T{-2}, T{0},
        T{ 0}, T{0}, T{-1}
    };

    Mat<3, 3, T> Q{};
    Mat<3, 3, T> S{};
    std::size_t stable_size{};

    if (!ordered_real_schur_stable(A, Q, S, stable_size)) {
        return false;
    }

    constexpr T tol = T{1e-10};

    const auto QS = Q * S;
    const auto A_rec = QS * transposed(Q);

    return
        stable_size == 2 &&

        S(0, 0) < T{} &&
        S(1, 1) < T{} &&
        S(2, 2) > T{} &&

        scalar_near(A_rec(0, 0), A(0, 0), tol) &&
        scalar_near(A_rec(1, 1), A(1, 1), tol) &&
        scalar_near(A_rec(2, 2), A(2, 2), tol) &&

        is_finite(Q) &&
        is_finite(S);
}

} // namespace detail

static_assert(requires(
    Mat<2, 2, double>& Q,
    Mat<2, 2, double>& S,
    std::size_t& stable_size
) {
    { ordschur_stable(Q, S, stable_size) } -> std::same_as<bool>;
});

static_assert(requires(
    const Mat<3, 3, double>& A,
    Mat<3, 3, double>& Q,
    Mat<3, 3, double>& S,
    std::size_t& stable_size
) {
    { ordered_real_schur_stable(A, Q, S, stable_size) } -> std::same_as<bool>;
});

static_assert(detail::ordschur_stable_diagonal_static_check<double>());
static_assert(detail::ordered_real_schur_stable_static_check<double>());

} // namespace simkit