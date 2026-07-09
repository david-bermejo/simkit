#pragma once

#include "mat.h"
#include "numeric.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace simkit {

// -----------------------------------------------------------------------------
// Real Schur decomposition
// -----------------------------------------------------------------------------
//
// Computes A = Q * T * Q^T, where Q is orthogonal and T is real
// quasi-upper-triangular. Complex-conjugate eigenvalue pairs appear as 2x2
// diagonal blocks in T.
//
// Implementation notes:
// - No dynamic allocation.
// - Householder reduction to Hessenberg form.
// - Implicit shifted QR iteration:
//   * single Wilkinson shift for real trailing 2x2 roots,
//   * Francis double-shift step for complex trailing 2x2 roots.
// - Q is accumulated explicitly.

template <std::size_t N, typename T = double>
struct SchurDecomposition {
    Mat<N, N, T> q{};
    Mat<N, N, T> t{};
};

namespace detail {

template <std::size_t N, typename T>
[[nodiscard]] constexpr bool schur_subdiagonal_is_small(
    const Mat<N, N, T>& h,
    std::size_t row,
    T tolerance,
    T scale
) noexcept {
    const T local_scale =
        abs_value(h(row - 1, row - 1)) +
        abs_value(h(row, row)) +
        scale;

    return abs_value(h(row, row - 1)) <= tolerance * local_scale;
}

template <std::size_t N, typename T>
constexpr void schur_cleanup_hessenberg(
    Mat<N, N, T>& h,
    std::size_t active,
    T tolerance,
    T scale
) noexcept {
    for (std::size_t r = 1; r < active; ++r) {
        if (schur_subdiagonal_is_small(h, r, tolerance, scale)) {
            h(r, r - 1) = T{};
        }
    }

    for (std::size_t r = 0; r < active; ++r) {
        for (std::size_t c = 0; c + 1 < r; ++c) {
            if (abs_value(h(r, c)) <= tolerance * scale) {
                h(r, c) = T{};
            }
        }
    }
}

template <std::size_t N, typename T>
constexpr void schur_apply_householder_similarity(
    Mat<N, N, T>& h,
    Mat<N, N, T>& q,
    std::size_t first,
    std::size_t count,
    const std::array<T, N>& v
) noexcept {
    T vv{};

    for (std::size_t i = 0; i < count; ++i) {
        vv += v[i] * v[i];
    }

    if (vv <= T{}) {
        return;
    }

    const T beta = T{2} / vv;

    // h <- H * h
    for (std::size_t c = 0; c < N; ++c) {
        T dot{};

        for (std::size_t i = 0; i < count; ++i) {
            dot += v[i] * h(first + i, c);
        }

        const T factor = beta * dot;

        for (std::size_t i = 0; i < count; ++i) {
            h(first + i, c) -= factor * v[i];
        }
    }

    // h <- h * H
    for (std::size_t r = 0; r < N; ++r) {
        T dot{};

        for (std::size_t i = 0; i < count; ++i) {
            dot += h(r, first + i) * v[i];
        }

        const T factor = beta * dot;

        for (std::size_t i = 0; i < count; ++i) {
            h(r, first + i) -= factor * v[i];
        }
    }

    // q <- q * H
    for (std::size_t r = 0; r < N; ++r) {
        T dot{};

        for (std::size_t i = 0; i < count; ++i) {
            dot += q(r, first + i) * v[i];
        }

        const T factor = beta * dot;

        for (std::size_t i = 0; i < count; ++i) {
            q(r, first + i) -= factor * v[i];
        }
    }
}

template <std::size_t N, typename T>
constexpr void schur_reduce_to_hessenberg(
    Mat<N, N, T>& h,
    Mat<N, N, T>& q,
    T tolerance,
    T scale
) noexcept {
    if constexpr (N <= 2) {
        (void)h;
        (void)q;
        (void)tolerance;
        (void)scale;
    } else {
        std::array<T, N> v{};

        for (std::size_t k = 0; k + 2 < N; ++k) {
            for (std::size_t i = 0; i < N; ++i) {
                v[i] = T{};
            }

            const std::size_t first = k + 1;
            const std::size_t count = N - first;

            T norm2{};

            for (std::size_t i = 0; i < count; ++i) {
                const T value = h(first + i, k);
                norm2 += value * value;
            }

            const T norm = sqrt_value(norm2);

            if (norm <= tolerance * scale) {
                continue;
            }

            const T x0 = h(first, k);
            const T alpha = (x0 <= T{}) ? norm : -norm;

            v[0] = x0 - alpha;

            for (std::size_t i = 1; i < count; ++i) {
                v[i] = h(first + i, k);
            }

            schur_apply_householder_similarity(h, q, first, count, v);

            for (std::size_t r = k + 2; r < N; ++r) {
                h(r, k) = T{};
            }
        }
    }
}

template <std::size_t N, typename T>
constexpr void schur_apply_givens_similarity(
    Mat<N, N, T>& h,
    Mat<N, N, T>& q,
    std::size_t i,
    T c,
    T s
) noexcept {
    const std::size_t j = i + 1;

    // h <- G^T * h
    for (std::size_t col = 0; col < N; ++col) {
        const T hi = h(i, col);
        const T hj = h(j, col);

        h(i, col) = c * hi + s * hj;
        h(j, col) = -s * hi + c * hj;
    }

    // h <- h * G
    for (std::size_t row = 0; row < N; ++row) {
        const T hi = h(row, i);
        const T hj = h(row, j);

        h(row, i) = c * hi + s * hj;
        h(row, j) = -s * hi + c * hj;
    }

    // q <- q * G
    for (std::size_t row = 0; row < N; ++row) {
        const T qi = q(row, i);
        const T qj = q(row, j);

        q(row, i) = c * qi + s * qj;
        q(row, j) = -s * qi + c * qj;
    }
}

template <std::size_t N, typename T>
constexpr void schur_single_shift_qr_step(
    Mat<N, N, T>& h,
    Mat<N, N, T>& q,
    std::size_t active,
    T shift
) noexcept {
    T x = h(0, 0) - shift;
    T z = h(1, 0);

    for (std::size_t k = 0; k + 1 < active; ++k) {
        const T r = sqrt_value(x * x + z * z);

        T c = T{1};
        T s = T{};

        if (r > T{}) {
            c = x / r;
            s = z / r;
        }

        schur_apply_givens_similarity(h, q, k, c, s);

        if (k > 0) {
            h(k + 1, k - 1) = T{};
        }

        if (k + 2 < active) {
            x = h(k + 1, k);
            z = h(k + 2, k);
        }
    }
}

template <std::size_t N, typename T>
constexpr void schur_double_shift_qr_step(
    Mat<N, N, T>& h,
    Mat<N, N, T>& q,
    std::size_t active
) noexcept {
    if constexpr (N <= 2) {
        (void)h;
        (void)q;
        (void)active;
        return;
    } else {
        if (active <= 2) {
            return;
        }

        const T a = h(active - 2, active - 2);
    const T b = h(active - 2, active - 1);
    const T c = h(active - 1, active - 2);
    const T d = h(active - 1, active - 1);

    const T shift_sum = a + d;
    const T shift_product = a * d - b * c;

    T x = h(0, 0) * h(0, 0) +
          h(0, 1) * h(1, 0) -
          shift_sum * h(0, 0) +
          shift_product;

    T y = h(1, 0) * (h(0, 0) + h(1, 1) - shift_sum);
    T z = (active > 2) ? h(1, 0) * h(2, 1) : T{};

    std::array<T, N> v{};

    for (std::size_t k = 0; k + 2 < active; ++k) {
        for (std::size_t i = 0; i < N; ++i) {
            v[i] = T{};
        }

        v[0] = x;
        v[1] = y;
        v[2] = z;

        const T norm = sqrt_value(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);

        if (norm > T{}) {
            const T alpha = (v[0] <= T{}) ? norm : -norm;
            v[0] -= alpha;

            schur_apply_householder_similarity(h, q, k, 3, v);

            if (k > 0) {
                h(k + 1, k - 1) = T{};
                h(k + 2, k - 1) = T{};
            }
        }

        x = h(k + 1, k);
        y = h(k + 2, k);
        z = (k + 3 < active) ? h(k + 3, k) : T{};
    }

    const std::size_t k = active - 2;

    for (std::size_t i = 0; i < N; ++i) {
        v[i] = T{};
    }

    v[0] = h(k, k - 1);
    v[1] = h(k + 1, k - 1);

    const T norm = sqrt_value(v[0] * v[0] + v[1] * v[1]);

    if (norm > T{}) {
        const T alpha = (v[0] <= T{}) ? norm : -norm;
        v[0] -= alpha;

        schur_apply_householder_similarity(h, q, k, 2, v);
        h(k + 1, k - 1) = T{};
    }
    }
}

template <std::size_t N, typename T>
[[nodiscard]] constexpr T schur_trailing_discriminant(
    const Mat<N, N, T>& h,
    std::size_t first
) noexcept {
    const T a = h(first, first);
    const T b = h(first, first + 1);
    const T c = h(first + 1, first);
    const T d = h(first + 1, first + 1);

    const T tr = a + d;
    const T det = a * d - b * c;

    return tr * tr - T{4} * det;
}

template <std::size_t N, typename T>
constexpr bool schur_triangularize_real_2x2_block(
    Mat<N, N, T>& h,
    Mat<N, N, T>& q,
    std::size_t first,
    T tolerance,
    T scale
) noexcept {
    const T a = h(first, first);
    const T b = h(first, first + 1);
    const T c = h(first + 1, first);
    const T d = h(first + 1, first + 1);

    if (abs_value(c) <= tolerance * (abs_value(a) + abs_value(d) + scale)) {
        h(first + 1, first) = T{};
        return true;
    }

    const T tr = a + d;
    const T det = a * d - b * c;
    const T disc = tr * tr - T{4} * det;

    if (disc < T{}) {
        return false;
    }

    const T root = sqrt_value(disc);
    const T lambda0 = T{0.5} * (tr + root);
    const T lambda1 = T{0.5} * (tr - root);

    T best_x{};
    T best_y{};
    T best_norm2 = -T{1};

    T x0{};
    T y0{};

    if (abs_value(b) > abs_value(c)) {
        x0 = b;
        y0 = lambda0 - a;
    } else {
        x0 = lambda0 - d;
        y0 = c;
    }

    T n2 = x0 * x0 + y0 * y0;

    if (n2 > best_norm2) {
        best_norm2 = n2;
        best_x = x0;
        best_y = y0;
    }

    if (abs_value(b) > abs_value(c)) {
        x0 = b;
        y0 = lambda1 - a;
    } else {
        x0 = lambda1 - d;
        y0 = c;
    }

    n2 = x0 * x0 + y0 * y0;

    if (n2 > best_norm2) {
        best_norm2 = n2;
        best_x = x0;
        best_y = y0;
    }

    if (best_norm2 <= tolerance * tolerance * scale * scale) {
        return false;
    }

    const T inv_norm = T{1} / sqrt_value(best_norm2);
    const T givens_c = best_x * inv_norm;
    const T givens_s = best_y * inv_norm;

    schur_apply_givens_similarity(h, q, first, givens_c, givens_s);
    h(first + 1, first) = T{};

    return true;
}

} // namespace detail

template <MatAnyReadable A, MatAnyWritable Q, MatAnyWritable TMat>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             SameMatShape<A, Q> &&
             SameMatShape<A, TMat> &&
             SameMatScalar<A, Q> &&
             SameMatScalar<A, TMat> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool real_schur(
    const A& a,
    Q& q,
    TMat& t,
    std::size_t max_iterations = 0,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;

    if (!is_finite(a)) {
        set_zero(q);
        set_zero(t);
        return false;
    }

    assign(a, t);
    set_identity(q);

    if constexpr (N == 1) {
        return true;
    } else {
        const T input_scale = detail::max_abs_entry(t);
        const T scale = (input_scale > T{1}) ? input_scale : T{1};

        if (max_iterations == 0) {
            max_iterations = 64 * N * N;
        }

        detail::schur_reduce_to_hessenberg(t, q, tolerance, scale);

        std::size_t active = N;
        std::size_t iterations = 0;

        while (active > 1) {
            detail::schur_cleanup_hessenberg(t, active, tolerance, scale);

            if (detail::schur_subdiagonal_is_small(t, active - 1, tolerance, scale)) {
                t(active - 1, active - 2) = T{};
                --active;
                continue;
            }

            if (active == 2) {
                const T disc = detail::schur_trailing_discriminant(t, 0);

                if (disc < T{}) {
                    active = 0;
                    continue;
                }

                if (detail::schur_triangularize_real_2x2_block(t, q, 0, tolerance, scale)) {
                    active = 0;
                    continue;
                }
            }

            if (active > 2 &&
                detail::schur_subdiagonal_is_small(t, active - 2, tolerance, scale)) {
                t(active - 2, active - 3) = T{};

                const std::size_t block = active - 2;
                const T disc = detail::schur_trailing_discriminant(t, block);

                if (disc < T{}) {
                    active -= 2;
                    continue;
                }

                if (detail::schur_triangularize_real_2x2_block(t, q, block, tolerance, scale)) {
                    active -= 2;
                    continue;
                }
            }

            if (iterations >= max_iterations) {
                return false;
            }

            const T a22 = t(active - 2, active - 2);
            const T a23 = t(active - 2, active - 1);
            const T a32 = t(active - 1, active - 2);
            const T a33 = t(active - 1, active - 1);

            const T tr = a22 + a33;
            const T det = a22 * a33 - a23 * a32;
            const T disc = tr * tr - T{4} * det;

            if (disc >= T{}) {
                const T root = sqrt_value(disc);
                const T shift0 = T{0.5} * (tr + root);
                const T shift1 = T{0.5} * (tr - root);
                const T shift = (abs_value(shift0 - a33) < abs_value(shift1 - a33))
                              ? shift0
                              : shift1;

                detail::schur_single_shift_qr_step(t, q, active, shift);
            } else {
                detail::schur_double_shift_qr_step(t, q, active);
            }

            ++iterations;
        }

        detail::schur_cleanup_hessenberg(t, N, tolerance, scale);
        return true;
    }
}

template <MatAnyReadable A>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] inline auto real_schur(
    const A& a,
    std::size_t max_iterations = 0,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;

    SchurDecomposition<N, T> out{};

    if (!real_schur(a, out.q, out.t, max_iterations, tolerance)) {
        throw std::runtime_error{
            "real_schur() failed: QR iteration did not converge."
        };
    }

    return out;
}

template <MatAnyReadable A, MatAnyWritable Q, MatAnyWritable TMat>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             SameMatShape<A, Q> &&
             SameMatShape<A, TMat> &&
             SameMatScalar<A, Q> &&
             SameMatScalar<A, TMat> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool schur(
    const A& a,
    Q& q,
    TMat& t,
    std::size_t max_iterations = 0,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    return real_schur(a, q, t, max_iterations, tolerance);
}

template <MatAnyReadable A>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] inline auto schur(
    const A& a,
    std::size_t max_iterations = 0,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) {
    return real_schur(a, max_iterations, tolerance);
}

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool scalar_near(T a, T b, T tolerance) noexcept {
    return abs_value(a - b) <= tolerance;
}

template <typename T>
[[nodiscard]] constexpr bool schur_diagonal_static_check() noexcept {
    const Mat<3, 3, T> A{
        T{1}, T{0}, T{0},
        T{0}, T{2}, T{0},
        T{0}, T{0}, T{3}
    };

    Mat<3, 3, T> Q{};
    Mat<3, 3, T> S{};

    if (!real_schur(A, Q, S)) {
        return false;
    }

    constexpr T tol = T{1e-10};

    return
        scalar_near(Q(0, 0), T{1}, tol) &&
        scalar_near(Q(1, 1), T{1}, tol) &&
        scalar_near(Q(2, 2), T{1}, tol) &&

        scalar_near(Q(0, 1), T{0}, tol) &&
        scalar_near(Q(0, 2), T{0}, tol) &&
        scalar_near(Q(1, 0), T{0}, tol) &&
        scalar_near(Q(1, 2), T{0}, tol) &&
        scalar_near(Q(2, 0), T{0}, tol) &&
        scalar_near(Q(2, 1), T{0}, tol) &&

        scalar_near(S(0, 0), T{1}, tol) &&
        scalar_near(S(1, 1), T{2}, tol) &&
        scalar_near(S(2, 2), T{3}, tol) &&

        scalar_near(S(1, 0), T{0}, tol) &&
        scalar_near(S(2, 0), T{0}, tol) &&
        scalar_near(S(2, 1), T{0}, tol);
}

template <typename T>
[[nodiscard]] constexpr bool schur_rotation_block_static_check() noexcept {
    // Already a valid real Schur 2x2 block.
    // Eigenvalues: -1 ± 2i, stable complex pair.
    const Mat<2, 2, T> A{
        T{-1}, T{ 2},
        T{-2}, T{-1}
    };

    Mat<2, 2, T> Q{};
    Mat<2, 2, T> S{};

    if (!real_schur(A, Q, S)) {
        return false;
    }

    constexpr T tol = T{1e-10};

    // We mainly check reconstruction instead of exact Q/S,
    // because Schur form is not unique for 2x2 blocks.
    const auto QS = Q * S;
    const auto A_rec = QS * transposed(Q);

    return
        scalar_near(A_rec(0, 0), A(0, 0), tol) &&
        scalar_near(A_rec(0, 1), A(0, 1), tol) &&
        scalar_near(A_rec(1, 0), A(1, 0), tol) &&
        scalar_near(A_rec(1, 1), A(1, 1), tol);
}

} // namespace detail

static_assert(requires(
    const Mat<3, 3, double>& A,
    Mat<3, 3, double>& Q,
    Mat<3, 3, double>& S
) {
    { real_schur(A, Q, S) } -> std::same_as<bool>;
});

static_assert(detail::schur_diagonal_static_check<double>());
static_assert(detail::schur_rotation_block_static_check<double>());

} // namespace simkit