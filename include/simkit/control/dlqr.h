#pragma once

#include "simkit/control/concepts.h"
#include "simkit/control/state_space.h"
#include "simkit/math/mat.h"
#include "simkit/math/numeric.h"

#include <cstddef>
#include <stdexcept>

namespace simkit::control {

template <
    std::size_t States,
    std::size_t Inputs,
    typename T = double
>
struct DlqrDecomposition {
    Mat<Inputs, States, T> k{};
    Mat<States, States, T> p{};
    std::size_t iterations = 0;
    bool converged = false;
};

// -----------------------------------------------------------------------------
// Discrete-time LQR / DARE solver through Riccati iteration
// -----------------------------------------------------------------------------
//
// Solves the discrete-time algebraic Riccati equation iteratively:
//
//     P = Q + A^T P A
//           - A^T P B (R + B^T P B)^-1 B^T P A
//
// and computes:
//
//     K = (R + B^T P B)^-1 B^T P A
//
// so that:
//
//     u[k] = -K x[k]
//

template <
    typename AMat,
    typename BMat,
    typename QMat,
    typename RMat
>
    requires DiscreteLqrProblem<AMat, BMat, QMat, RMat>
[[nodiscard]] constexpr auto dlqr(
    const AMat& a,
    const BMat& b,
    const QMat& q_weight,
    const RMat& r_weight,
    mat_value_t<AMat> tolerance =
        default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100},
    std::size_t max_iterations = 1000
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;

    DlqrDecomposition<N, M, T> result{};

    if (!is_finite(a) ||
        !is_finite(b) ||
        !is_finite(q_weight) ||
        !is_finite(r_weight)) {
        set_zero(result.k);
        set_zero(result.p);
        result.iterations = 0;
        result.converged = false;
        return result;
    }

    Mat<N, N, T> p{};
    assign(q_weight, p);
    symmetrize(p);

    const auto a_t = transposed(a);
    const auto b_t = transposed(b);

    for (std::size_t iter = 0; iter < max_iterations; ++iter) {
        const auto p_a = p * a;
        const auto p_b = p * b;

        const auto s = symmetrized(r_weight + b_t * p_b);
        const auto rhs = b_t * p_a;

        Mat<M, N, T> k_iter{};

        if (!solve_spd(s, rhs, k_iter, tolerance)) {
            result.p = p;
            result.iterations = iter;
            result.converged = false;
            set_zero(result.k);
            return result;
        }

        auto p_next =
            q_weight
          + a_t * p_a
          - a_t * p_b * k_iter;

        symmetrize(p_next);

        if (is_approx(p_next, p, tolerance)) {
            result.p = p_next;
            result.iterations = iter + 1;
            result.converged = true;

            const auto p_final_a = result.p * a;
            const auto p_final_b = result.p * b;

            const auto s_final = r_weight + b_t * p_final_b;
            const auto rhs_final = b_t * p_final_a;

            if (!linsolve(s_final, rhs_final, result.k, tolerance)) {
                result.converged = false;
                set_zero(result.k);
            }

            return result;
        }

        p = p_next;
    }

    result.p = p;
    result.iterations = max_iterations;
    result.converged = false;

    const auto p_final_a = result.p * a;
    const auto p_final_b = result.p * b;

    const auto s_final = symmetrized(r_weight + b_t * p_final_b);
    const auto rhs_final = b_t * p_final_a;

    if (!solve_spd(s_final, rhs_final, result.k, tolerance)) {
        set_zero(result.k);
    }

    return result;
}

template <
    typename AMat,
    typename BMat,
    typename QMat,
    typename RMat
>
    requires DiscreteLqrProblem<AMat, BMat, QMat, RMat>
[[nodiscard]] inline auto dlqr_gain(
    const AMat& a,
    const BMat& b,
    const QMat& q_weight,
    const RMat& r_weight,
    mat_value_t<AMat> tolerance =
        default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100},
    std::size_t max_iterations = 1000
) {
    const auto result = dlqr(
        a,
        b,
        q_weight,
        r_weight,
        tolerance,
        max_iterations
    );

    if (!result.converged) {
        throw std::runtime_error{
            "dlqr_gain() failed: Riccati iteration did not converge."
        };
    }

    return result.k;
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
    typename RMat
>
    requires DiscreteLqrProblem<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        QMat,
        RMat
    >
[[nodiscard]] constexpr auto dlqr(
    const StateSpaceDiscrete<States, Inputs, Outputs, T>& sys,
    const QMat& q_weight,
    const RMat& r_weight,
    T tolerance = default_tolerance<T>() * T{100},
    std::size_t max_iterations = 1000
) noexcept {
    return dlqr(
        sys.a,
        sys.b,
        q_weight,
        r_weight,
        tolerance,
        max_iterations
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
    requires DiscreteLqrProblem<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        QMat,
        RMat
    >
[[nodiscard]] inline auto dlqr_gain(
    const StateSpaceDiscrete<States, Inputs, Outputs, T>& sys,
    const QMat& q_weight,
    const RMat& r_weight,
    T tolerance = default_tolerance<T>() * T{100},
    std::size_t max_iterations = 1000
) {
    return dlqr_gain(
        sys.a,
        sys.b,
        q_weight,
        r_weight,
        tolerance,
        max_iterations
    );
}

} // namespace simkit::control