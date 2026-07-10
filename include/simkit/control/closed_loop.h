#pragma once

#include "simkit/control/concepts.h"
#include "simkit/control/state_space.h"
#include "simkit/math/mat.h"

#include <concepts>

namespace simkit::control {

// -----------------------------------------------------------------------------
// Closed-loop state matrix
// -----------------------------------------------------------------------------
//
// For:
//
//     u = -K x
//
// computes:
//
//     Acl = A - B K
//

template <typename AMat, typename BMat, typename KMat, typename OutMat>
    requires ClosedLoopMatrixOutput<AMat, BMat, KMat, OutMat>
constexpr void closed_loop_matrix(
    const AMat& a,
    const BMat& b,
    const KMat& k,
    OutMat& out
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    Mat<N, N, T> bk{};
    multiply(b, k, bk);

    for (std::size_t i = 0; i < N * N; ++i) {
        out[i] = a[i] - bk[i];
    }
}

template <typename AMat, typename BMat, typename KMat>
    requires StateFeedbackGain<AMat, BMat, KMat>
[[nodiscard]] constexpr auto closed_loop_matrix(
    const AMat& a,
    const BMat& b,
    const KMat& k
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    Mat<N, N, T> out{};
    closed_loop_matrix(a, b, k, out);
    return out;
}

// Convenience alias for LQR/LQI code.
template <typename AMat, typename BMat, typename KMat, typename OutMat>
    requires ClosedLoopMatrixOutput<AMat, BMat, KMat, OutMat>
constexpr void lqr_closed_loop(
    const AMat& a,
    const BMat& b,
    const KMat& k,
    OutMat& out
) noexcept {
    closed_loop_matrix(a, b, k, out);
}

template <typename AMat, typename BMat, typename KMat>
    requires StateFeedbackGain<AMat, BMat, KMat>
[[nodiscard]] constexpr auto lqr_closed_loop(
    const AMat& a,
    const BMat& b,
    const KMat& k
) noexcept {
    return closed_loop_matrix(a, b, k);
}

// -----------------------------------------------------------------------------
// State-space overloads
// -----------------------------------------------------------------------------

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename KMat,
    typename OutMat
>
    requires ClosedLoopMatrixOutput<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        KMat,
        OutMat
    >
constexpr void closed_loop_matrix(
    const StateSpaceContinuous<States, Inputs, Outputs, T>& sys,
    const KMat& k,
    OutMat& out
) noexcept {
    closed_loop_matrix(sys.a, sys.b, k, out);
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename KMat
>
    requires StateFeedbackGain<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        KMat
    >
[[nodiscard]] constexpr auto closed_loop_matrix(
    const StateSpaceContinuous<States, Inputs, Outputs, T>& sys,
    const KMat& k
) noexcept {
    return closed_loop_matrix(sys.a, sys.b, k);
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename KMat,
    typename OutMat
>
    requires ClosedLoopMatrixOutput<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        KMat,
        OutMat
    >
constexpr void closed_loop_matrix(
    const StateSpaceDiscrete<States, Inputs, Outputs, T>& sys,
    const KMat& k,
    OutMat& out
) noexcept {
    closed_loop_matrix(sys.a, sys.b, k, out);
}

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename KMat
>
    requires StateFeedbackGain<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        KMat
    >
[[nodiscard]] constexpr auto closed_loop_matrix(
    const StateSpaceDiscrete<States, Inputs, Outputs, T>& sys,
    const KMat& k
) noexcept {
    return closed_loop_matrix(sys.a, sys.b, k);
}

} // namespace simkit::control