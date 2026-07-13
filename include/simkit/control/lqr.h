#pragma once

#include "simkit/math/mat.h"
#include "simkit/math/ordschur.h"
#include "simkit/math/numeric.h"
#include "simkit/control/concepts.h"
#include "simkit/control/state_space.h"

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
// - R must be symmetric positive definite.
// - (A, B) must be stabilizable.
// - (Q^(1/2), A) must be detectable.
// - The Hamiltonian must have no eigenvalues on the imaginary axis.

template <std::size_t States, std::size_t Inputs, typename T = double>
struct LqrDecomposition {
    Mat<Inputs, States, T> k{};
    Mat<States, States, T> p{};
};

template <
    typename AMat,
    typename BMat,
    typename QMat,
    typename RMat,
    typename KMat,
    typename PMat
>
    requires ContinuousLqrOutput<AMat, BMat, QMat, RMat, KMat, PMat>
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

    if (!is_finite(a) ||
        !is_finite(b) ||
        !is_finite(q_weight) ||
        !is_finite(r_weight)) {
        set_zero(k);
        set_zero(p);
        return false;
    }

    // X = R^{-1} B^T, computed by solving the SPD system:
    //
    //     R X = B^T
    //
    Mat<M, N, T> bt{};
    transpose(b, bt);

    Mat<M, N, T> r_inv_bt{};

    if (!solve_spd(r_weight, bt, r_inv_bt, tolerance)) {
        set_zero(k);
        set_zero(p);
        return false;
    }

    // G = B R^{-1} B^T.
    Mat<N, N, T> g{};
    multiply(b, r_inv_bt, g);
    symmetrize(g);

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
    symmetrize(p);

    // K = R^{-1} B^T P.
    multiply(r_inv_bt, p, k);

    return is_finite(k) && is_finite(p);
}

template <
    typename AMat,
    typename BMat,
    typename QMat,
    typename RMat
>
    requires ContinuousLqrProblem<AMat, BMat, QMat, RMat>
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
// State-space overloads
// -----------------------------------------------------------------------------

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename QMat,
    typename RMat,
    typename KMat,
    typename PMat
>
    requires ContinuousLqrOutput<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        QMat,
        RMat,
        KMat,
        PMat
    >
[[nodiscard]] constexpr bool lqr_continuous(
    const StateSpaceContinuous<States, Inputs, Outputs, T>& sys,
    const QMat& q_weight,
    const RMat& r_weight,
    KMat& k,
    PMat& p,
    std::size_t max_schur_iterations = 0,
    T tolerance = default_tolerance<T>() * T{100}
) noexcept {
    return lqr_continuous(
        sys.a,
        sys.b,
        q_weight,
        r_weight,
        k,
        p,
        max_schur_iterations,
        tolerance
    );
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename QMat,
    typename RMat
>
    requires ContinuousLqrProblem<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        QMat,
        RMat
    >
[[nodiscard]] inline auto lqr_continuous(
    const StateSpaceContinuous<States, Inputs, Outputs, T>& sys,
    const QMat& q_weight,
    const RMat& r_weight,
    std::size_t max_schur_iterations = 0,
    T tolerance = default_tolerance<T>() * T{100}
) {
    return lqr_continuous(
        sys.a,
        sys.b,
        q_weight,
        r_weight,
        max_schur_iterations,
        tolerance
    );
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename QMat,
    typename RMat,
    typename KMat,
    typename PMat
>
    requires ContinuousLqrOutput<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        QMat,
        RMat,
        KMat,
        PMat
    >
[[nodiscard]] constexpr bool lqr(
    const StateSpaceContinuous<States, Inputs, Outputs, T>& sys,
    const QMat& q_weight,
    const RMat& r_weight,
    KMat& k,
    PMat& p,
    std::size_t max_schur_iterations = 0,
    T tolerance = default_tolerance<T>() * T{100}
) noexcept {
    return lqr_continuous(
        sys,
        q_weight,
        r_weight,
        k,
        p,
        max_schur_iterations,
        tolerance
    );
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename QMat,
    typename RMat
>
    requires ContinuousLqrProblem<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        QMat,
        RMat
    >
[[nodiscard]] inline auto lqr(
    const StateSpaceContinuous<States, Inputs, Outputs, T>& sys,
    const QMat& q_weight,
    const RMat& r_weight,
    std::size_t max_schur_iterations = 0,
    T tolerance = default_tolerance<T>() * T{100}
) {
    return lqr_continuous(
        sys,
        q_weight,
        r_weight,
        max_schur_iterations,
        tolerance
    );
}

} // namespace simkit::control