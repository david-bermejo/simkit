#pragma once

#include "simkit/control/concepts.h"
#include "simkit/control/state_space.h"
#include "simkit/control/lqr.h"
#include "simkit/math/mat.h"

#include <concepts>
#include <cstddef>
#include <stdexcept>

namespace simkit::control {

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Integrators,
    typename T = double
>
struct LqiDecomposition {
    Mat<Inputs, States + Integrators, T> k{};
    Mat<Inputs, States, T> kx{};
    Mat<Inputs, Integrators, T> ki{};
    Mat<States + Integrators, States + Integrators, T> p{};
};

namespace detail {

template <
    typename AMat,
    typename BMat,
    typename CIntegratorMat,
    typename AAugMat,
    typename BAugMat
>
    requires ContinuousLqiAugmentedOutput<
        AMat,
        BMat,
        CIntegratorMat,
        AAugMat,
        BAugMat
    >
constexpr void build_lqi_continuous_augmented_system(
    const AMat& a,
    const BMat& b,
    const CIntegratorMat& c_integrator,
    AAugMat& a_aug,
    BAugMat& b_aug
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;
    constexpr std::size_t I = mat_rows_v<CIntegratorMat>;

    set_zero(a_aug);
    set_zero(b_aug);

    // A_aug = [ A   0
    //          -Ci  0 ]
    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            a_aug(r, c) = a(r, c);
        }
    }

    for (std::size_t r = 0; r < I; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            a_aug(N + r, c) = -c_integrator(r, c);
        }
    }

    // B_aug = [ B
    //           0 ]
    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < M; ++c) {
            b_aug(r, c) = b(r, c);
        }
    }
}

} // namespace detail

// -----------------------------------------------------------------------------
// Continuous-time LQI
// -----------------------------------------------------------------------------
//
// Integrator convention:
//
//     x_i_dot = r - C_i x
//
// For the homogeneous LQR design:
//
//     x_i_dot = -C_i x
//
// Augmented system:
//
//     [x_dot  ] = [ A   0 ] [x  ] + [B] u
//     [x_i_dot]   [-Ci  0 ] [x_i]   [0]
//
// LQR law:
//
//     u = -K_aug [x; x_i]
//
// where:
//
//     K_aug = [Kx Ki]
//

template <
    typename AMat,
    typename BMat,
    typename CIntegratorMat,
    typename QAugMat,
    typename RMat,
    typename KAugMat,
    typename PMat
>
    requires ContinuousLqiOutput<
        AMat,
        BMat,
        CIntegratorMat,
        QAugMat,
        RMat,
        KAugMat,
        PMat
    >
[[nodiscard]] constexpr bool lqi_continuous(
    const AMat& a,
    const BMat& b,
    const CIntegratorMat& c_integrator,
    const QAugMat& q_aug,
    const RMat& r_weight,
    KAugMat& k_aug,
    PMat& p,
    std::size_t max_schur_iterations = 0,
    mat_value_t<AMat> tolerance =
        default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;
    constexpr std::size_t I = mat_rows_v<CIntegratorMat>;
    constexpr std::size_t NA = N + I;

    if (!is_finite(a) ||
        !is_finite(b) ||
        !is_finite(c_integrator) ||
        !is_finite(q_aug) ||
        !is_finite(r_weight)) {
        set_zero(k_aug);
        set_zero(p);
        return false;
    }

    Mat<NA, NA, T> a_aug{};
    Mat<NA, M, T> b_aug{};

    detail::build_lqi_continuous_augmented_system(
        a,
        b,
        c_integrator,
        a_aug,
        b_aug
    );

    if (!lqr_continuous(
            a_aug,
            b_aug,
            q_aug,
            r_weight,
            k_aug,
            p,
            max_schur_iterations,
            tolerance
        )) {
        set_zero(k_aug);
        set_zero(p);
        return false;
    }

    return is_finite(k_aug) && is_finite(p);
}

template <
    typename AMat,
    typename BMat,
    typename CIntegratorMat,
    typename QAugMat,
    typename RMat
>
    requires ContinuousLqiProblem<
        AMat,
        BMat,
        CIntegratorMat,
        QAugMat,
        RMat
    >
[[nodiscard]] inline auto lqi_continuous(
    const AMat& a,
    const BMat& b,
    const CIntegratorMat& c_integrator,
    const QAugMat& q_aug,
    const RMat& r_weight,
    std::size_t max_schur_iterations = 0,
    mat_value_t<AMat> tolerance =
        default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;
    constexpr std::size_t I = mat_rows_v<CIntegratorMat>;

    LqiDecomposition<N, M, I, T> out{};

    if (!lqi_continuous(
            a,
            b,
            c_integrator,
            q_aug,
            r_weight,
            out.k,
            out.p,
            max_schur_iterations,
            tolerance
        )) {
        throw std::runtime_error{
            "lqi_continuous() failed: augmented CARE has no numerically stable stabilizing solution."
        };
    }

    for (std::size_t r = 0; r < M; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            out.kx(r, c) = out.k(r, c);
        }

        for (std::size_t c = 0; c < I; ++c) {
            out.ki(r, c) = out.k(r, N + c);
        }
    }

    return out;
}

// -----------------------------------------------------------------------------
// State-space overloads
// -----------------------------------------------------------------------------

template <
    std::size_t States,
    std::size_t Inputs,
    std::size_t Outputs,
    typename T,
    typename CIntegratorMat,
    typename QAugMat,
    typename RMat,
    typename KAugMat,
    typename PMat
>
    requires ContinuousLqiOutput<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        CIntegratorMat,
        QAugMat,
        RMat,
        KAugMat,
        PMat
    >
[[nodiscard]] constexpr bool lqi_continuous(
    const StateSpaceContinuous<States, Inputs, Outputs, T>& sys,
    const CIntegratorMat& c_integrator,
    const QAugMat& q_aug,
    const RMat& r_weight,
    KAugMat& k_aug,
    PMat& p,
    std::size_t max_schur_iterations = 0,
    T tolerance = default_tolerance<T>() * T{100}
) noexcept {
    return lqi_continuous(
        sys.a,
        sys.b,
        c_integrator,
        q_aug,
        r_weight,
        k_aug,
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
    typename CIntegratorMat,
    typename QAugMat,
    typename RMat
>
    requires ContinuousLqiProblem<
        Mat<States, States, T>,
        Mat<States, Inputs, T>,
        CIntegratorMat,
        QAugMat,
        RMat
    >
[[nodiscard]] inline auto lqi_continuous(
    const StateSpaceContinuous<States, Inputs, Outputs, T>& sys,
    const CIntegratorMat& c_integrator,
    const QAugMat& q_aug,
    const RMat& r_weight,
    std::size_t max_schur_iterations = 0,
    T tolerance = default_tolerance<T>() * T{100}
) {
    return lqi_continuous(
        sys.a,
        sys.b,
        c_integrator,
        q_aug,
        r_weight,
        max_schur_iterations,
        tolerance
    );
}

} // namespace simkit::control