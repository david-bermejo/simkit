#pragma once

#include "simkit/math/mat.h"
#include "simkit/math/ordschur.h"
#include "simkit/math/numeric.h"

#include <concepts>
#include <cstddef>
#include <stdexcept>

namespace simkit::control {

// -----------------------------------------------------------------------------
// Continuous-time LQR / CARE solver through ordered real Schur
// -----------------------------------------------------------------------------
//
// Solves
//
//     A^T P + P A - P B R^{-1} B^T P + Q = 0
//
// and computes
//
//     K = R^{-1} B^T P
//
// so that the stabilizing control law is
//
//     u = -K x.
//
// The implementation forms the Hamiltonian matrix
//
//     H = [ A             -B R^{-1} B^T ]
//         [ -Q            -A^T          ]
//
// computes its ordered real Schur decomposition, and extracts the invariant
// subspace associated with the eigenvalues in the open left half-plane.
//
// Preconditions for a stabilizing solution:
// - R must be nonsingular, normally symmetric positive definite.
// - (A, B) must be stabilizable.
// - (Q^(1/2), A) must be detectable.
// - The Hamiltonian must have no eigenvalues on the imaginary axis.

namespace detail {

template <MatAnyWritable M>
    requires (mat_rows_v<M> == mat_cols_v<M>) &&
             std::floating_point<mat_value_t<M>>
constexpr void symmetrize_in_place(M& m) noexcept {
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

template <std::size_t States, std::size_t Inputs, typename T = double>
struct LqrDecomposition {
    Mat<Inputs, States, T> k{};
    Mat<States, States, T> p{};
};

template <
    MatAnyReadable AMat,
    MatAnyReadable BMat,
    MatAnyReadable QMat,
    MatAnyReadable RMat,
    MatAnyWritable KMat,
    MatAnyWritable PMat
>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<QMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<QMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_rows_v<AMat>) &&
             (mat_rows_v<RMat> == mat_cols_v<BMat>) &&
             (mat_cols_v<RMat> == mat_cols_v<BMat>) &&
             (mat_rows_v<KMat> == mat_cols_v<BMat>) &&
             (mat_cols_v<KMat> == mat_rows_v<AMat>) &&
             (mat_rows_v<PMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<PMat> == mat_cols_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<QMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<RMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<KMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<PMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool lqr_continuous(
    const AMat& a,
    const BMat& b,
    const QMat& q_weight,
    const RMat& r_weight,
    KMat& k,
    PMat& p,
    std::size_t max_schur_iterations = 0,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;
    constexpr std::size_t HN = 2 * N;

    if (!is_finite(a) || !is_finite(b) || !is_finite(q_weight) || !is_finite(r_weight)) {
        set_zero(k);
        set_zero(p);
        return false;
    }

    // R^{-1} B^T, computed as a solve instead of explicitly inverting R.
    Mat<M, N, T> bt{};
    transpose(b, bt);

    Mat<M, N, T> r_inv_bt{};

    if (!linsolve(r_weight, bt, r_inv_bt, tolerance)) {
        set_zero(k);
        set_zero(p);
        return false;
    }

    // G = B R^{-1} B^T.
    Mat<N, N, T> g{};
    multiply(b, r_inv_bt, g);

    // Hamiltonian matrix.
    Mat<HN, HN, T> h{};

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            h(r, c) = a(r, c);
            h(r, N + c) = -g(r, c);
            h(N + r, c) = -q_weight(r, c);
            h(N + r, N + c) = -a(c, r);
        }
    }

    // Ordered Schur decomposition of H. The first N columns of z must span the
    // stable invariant subspace for the stabilizing CARE solution.
    Mat<HN, HN, T> z{};
    Mat<HN, HN, T> s{};
    std::size_t stable_size{};

    if (!ordered_real_schur_stable(h, z, s, stable_size, max_schur_iterations, tolerance)) {
        set_zero(k);
        set_zero(p);
        return false;
    }

    if (stable_size != N) {
        set_zero(k);
        set_zero(p);
        return false;
    }

    Mat<N, N, T> u1{};
    Mat<N, N, T> u2{};

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            u1(r, c) = z(r, c);
            u2(r, c) = z(N + r, c);
        }
    }

    // P = U2 * U1^{-1}; solve transposed form to avoid explicit inverse:
    // U1^T * P^T = U2^T.
    Mat<N, N, T> u1_t{};
    Mat<N, N, T> u2_t{};
    Mat<N, N, T> p_t{};

    transpose(u1, u1_t);
    transpose(u2, u2_t);

    if (!linsolve(u1_t, u2_t, p_t, tolerance)) {
        set_zero(k);
        set_zero(p);
        return false;
    }

    transpose(p_t, p);
    detail::symmetrize_in_place(p);

    // K = R^{-1} B^T P.
    multiply(r_inv_bt, p, k);

    return is_finite(k) && is_finite(p);
}

template <MatAnyReadable AMat, MatAnyReadable BMat, MatAnyReadable QMat, MatAnyReadable RMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<QMat> == mat_rows_v<AMat>) &&
             (mat_cols_v<QMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_rows_v<AMat>) &&
             (mat_rows_v<RMat> == mat_cols_v<BMat>) &&
             (mat_cols_v<RMat> == mat_cols_v<BMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<QMat>> &&
             std::same_as<mat_value_t<AMat>, mat_value_t<RMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] inline auto lqr_continuous(
    const AMat& a,
    const BMat& b,
    const QMat& q_weight,
    const RMat& r_weight,
    std::size_t max_schur_iterations = 0,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;

    LqrDecomposition<N, M, T> out{};

    if (!lqr_continuous(a, b, q_weight, r_weight, out.k, out.p, max_schur_iterations, tolerance)) {
        throw std::runtime_error{
            "lqr_continuous() failed: CARE has no numerically stable stabilizing solution."
        };
    }

    return out;
}

template <
    MatAnyReadable AMat,
    MatAnyReadable BMat,
    MatAnyReadable QMat,
    MatAnyReadable RMat,
    MatAnyWritable KMat,
    MatAnyWritable PMat
>
    requires requires(
        const AMat& a,
        const BMat& b,
        const QMat& q,
        const RMat& r,
        KMat& k,
        PMat& p,
        mat_value_t<AMat> tolerance
    ) {
        lqr_continuous(a, b, q, r, k, p, std::size_t{}, tolerance);
    }
[[nodiscard]] constexpr bool lqr(
    const AMat& a,
    const BMat& b,
    const QMat& q_weight,
    const RMat& r_weight,
    KMat& k,
    PMat& p,
    std::size_t max_schur_iterations = 0,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    return lqr_continuous(a, b, q_weight, r_weight, k, p, max_schur_iterations, tolerance);
}

template <MatAnyReadable AMat, MatAnyReadable BMat, MatAnyReadable QMat, MatAnyReadable RMat>
    requires requires(
        const AMat& a,
        const BMat& b,
        const QMat& q,
        const RMat& r,
        mat_value_t<AMat> tolerance
    ) {
        lqr_continuous(a, b, q, r, std::size_t{}, tolerance);
    }
[[nodiscard]] inline auto lqr(
    const AMat& a,
    const BMat& b,
    const QMat& q_weight,
    const RMat& r_weight,
    std::size_t max_schur_iterations = 0,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    return lqr_continuous(a, b, q_weight, r_weight, max_schur_iterations, tolerance);
}

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

static_assert(std::same_as<
    decltype(LqrDecomposition<3, 2, float>{}.k),
    Mat<2, 3, float>
>);

static_assert(std::same_as<
    decltype(LqrDecomposition<3, 2, float>{}.p),
    Mat<3, 3, float>
>);

static_assert(requires(
    const Mat<2, 2, double>& a,
    const Mat<2, 1, double>& b,
    const Mat<2, 2, double>& q,
    const Mat<1, 1, double>& r,
    Mat<1, 2, double>& k,
    Mat<2, 2, double>& p
) {
    { lqr_continuous(a, b, q, r, k, p) } -> std::same_as<bool>;
    { lqr(a, b, q, r, k, p) } -> std::same_as<bool>;
});

static_assert(requires(
    const Mat<2, 2, double>& a,
    const Mat<2, 1, double>& b,
    const Mat<2, 2, double>& q,
    const Mat<1, 1, double>& r
) {
    { lqr_continuous(a, b, q, r) } -> std::same_as<LqrDecomposition<2, 1, double>>;
    { lqr(a, b, q, r) } -> std::same_as<LqrDecomposition<2, 1, double>>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool scalar_near(T a, T b, T tolerance) noexcept {
    return abs_value(a - b) <= tolerance;
}

template <typename T>
[[nodiscard]] constexpr bool lqr_continuous_double_integrator_static_check() noexcept {
    const Mat<2, 2, T> a{
        T{0}, T{1},
        T{0}, T{0}
    };

    const Mat<2, 1, T> b{
        T{0},
        T{1}
    };

    const Mat<2, 2, T> q{
        T{1}, T{0},
        T{0}, T{1}
    };

    const Mat<1, 1, T> r{
        T{1}
    };

    Mat<1, 2, T> k{};
    Mat<2, 2, T> p{};

    constexpr std::size_t max_schur_iterations = 256;
    constexpr T solver_tolerance = T{1e-12};

    if (!lqr_continuous(a, b, q, r, k, p, max_schur_iterations, solver_tolerance)) {
        return false;
    }

    constexpr T sqrt3 = T{1.7320508075688772935274463415058723669428};
    constexpr T check_tolerance = T{1e-7};

    return scalar_near(k(0, 0), T{1}, check_tolerance) &&
           scalar_near(k(0, 1), sqrt3, check_tolerance) &&

           scalar_near(p(0, 0), sqrt3, check_tolerance) &&
           scalar_near(p(0, 1), T{1}, check_tolerance) &&
           scalar_near(p(1, 0), T{1}, check_tolerance) &&
           scalar_near(p(1, 1), sqrt3, check_tolerance);
}

template <typename KMat>
concept AcceptsDoubleIntegratorLqrK = requires(
    const Mat<2, 2, double>& a,
    const Mat<2, 1, double>& b,
    const Mat<2, 2, double>& q,
    const Mat<1, 1, double>& r,
    KMat& k,
    Mat<2, 2, double>& p
) {
    lqr_continuous(a, b, q, r, k, p);
};

} // namespace detail

static_assert(detail::AcceptsDoubleIntegratorLqrK<Mat<1, 2, double>>);
static_assert(!detail::AcceptsDoubleIntegratorLqrK<Mat<2, 1, double>>);

static_assert(detail::lqr_continuous_double_integrator_static_check<double>());

} // namespace simkit::control