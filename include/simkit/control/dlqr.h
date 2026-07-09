#pragma once

#include "simkit/math/mat.h"
#include "simkit/math/numeric.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace simkit::control {

template <
    std::size_t N,
    std::size_t M,
    typename T = double
>
struct DiscreteLqrResult {
    Mat<M, N, T> K{};
    Mat<N, N, T> P{};
    std::size_t iterations = 0;
    bool converged = false;
};

template <
    std::size_t N,
    std::size_t M,
    typename T = double
>
[[nodiscard]] constexpr DiscreteLqrResult<N, M, T> dlqr(
    const Mat<N, N, T>& A,
    const Mat<N, M, T>& B,
    const Mat<N, N, T>& Q,
    const Mat<M, M, T>& R,
    T tolerance = default_tolerance<T>(),
    std::size_t max_iterations = 1000
) {
    DiscreteLqrResult<N, M, T> result{};

    Mat<N, N, T> P = Q;

    const auto At = transposed(A);
    const auto Bt = transposed(B);

    for (std::size_t iter = 0; iter < max_iterations; ++iter) {
        const auto PA = P * A;
        const auto PB = P * B;

        const auto S = R + Bt * PB;

        const auto BtPA = Bt * PA;

        Mat<M, N, T> K_iter{};

        if (!linsolve(S, BtPA, K_iter, tolerance)) {
            result.P = P;
            result.iterations = iter;
            result.converged = false;
            set_zero(result.K);
            return result;
        }

        const auto P_next =
            Q
          + At * PA
          - At * PB * K_iter;

        if (is_approx(P_next, P, tolerance)) {
            result.P = P_next;
            result.iterations = iter + 1;
            result.converged = true;

            const auto P_final_A =
                result.P * A;

            const auto P_final_B =
                result.P * B;

            const auto S_final =
                R + Bt * P_final_B;

            const auto rhs_final =
                Bt * P_final_A;

            if (!linsolve(S_final, rhs_final, result.K, tolerance)) {
                result.converged = false;
                set_zero(result.K);
            }

            return result;
        }

        P = P_next;
    }

    result.P = P;
    result.iterations = max_iterations;
    result.converged = false;

    const auto P_final_A =
        result.P * A;

    const auto P_final_B =
        result.P * B;

    const auto S_final =
        R + Bt * P_final_B;

    const auto rhs_final =
        Bt * P_final_A;

    if (!linsolve(S_final, rhs_final, result.K, tolerance)) {
        set_zero(result.K);
    }

    return result;
}

template <
    std::size_t N,
    std::size_t M,
    typename T = double
>
[[nodiscard]] inline Mat<M, N, T> dlqr_gain(
    const Mat<N, N, T>& A,
    const Mat<N, M, T>& B,
    const Mat<N, N, T>& Q,
    const Mat<M, M, T>& R,
    T tolerance = default_tolerance<T>(),
    std::size_t max_iterations = 1000
) {
    const auto result = dlqr(A, B, Q, R, tolerance, max_iterations);

    if (!result.converged) {
        throw std::runtime_error{
            "dlqr_gain() failed: Riccati iteration did not converge."
        };
    }

    return result.K;
}

static_assert([] {
    const Mat1 A{1.0};
    const Mat1 B{1.0};
    const Mat1 Q{1.0};
    const Mat1 R{1.0};

    const auto result = dlqr(A, B, Q, R, 1e-12, 200);

    if (!result.converged) {
        return false;
    }

    constexpr double expected_P = 1.6180339887498948482;
    constexpr double expected_K = 0.6180339887498948482;

    return abs_value(result.P(0, 0) - expected_P) < 1e-10
        && abs_value(result.K(0, 0) - expected_K) < 1e-10;
}());

} // namespace simkit::control