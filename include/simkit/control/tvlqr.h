#pragma once

#include "simkit/math/mat.h"
#include "simkit/math/numeric.h"

#include <concepts>
#include <cstddef>
#include <span>

namespace simkit::control {

template <std::size_t States, std::size_t Inputs, std::floating_point T>
[[nodiscard]] constexpr bool tvlqr_discrete(
    std::span<const Mat<States, States, T>> a,
    std::span<const Mat<States, Inputs, T>> b,
    std::span<const Mat<States, States, T>> q_weight,
    std::span<const Mat<Inputs, Inputs, T>> r_weight,
    const Mat<States, States, T>& q_terminal,
    std::span<Mat<Inputs, States, T>> k,
    std::span<Mat<States, States, T>> p,
    std::size_t& failed_stage,
    T tolerance = default_tolerance<T>() * T{100}
) noexcept {
    const std::size_t horizon = a.size();

    // Required dimensions:
    //
    // A, B, Q, R, K: horizon elements
    // P:             horizon + 1 elements
    if (horizon == 0 ||
        b.size() != horizon ||
        q_weight.size() != horizon ||
        r_weight.size() != horizon ||
        k.size() != horizon ||
        p.size() != horizon + 1) {
        failed_stage = horizon;
        return false;
    }

    if (!is_finite(q_terminal)) {
        failed_stage = horizon;
        return false;
    }

    p[horizon] = q_terminal;
    symmetrize(p[horizon]);

    for (std::size_t reverse = horizon; reverse > 0; --reverse) {
        const std::size_t stage = reverse - 1;

        const auto& a_k = a[stage];
        const auto& b_k = b[stage];
        const auto& q_k = q_weight[stage];
        const auto& r_k = r_weight[stage];
        const auto& p_next = p[stage + 1];

        if (!is_finite(a_k) ||
            !is_finite(b_k) ||
            !is_finite(q_k) ||
            !is_finite(r_k) ||
            !is_finite(p_next)) {
            failed_stage = stage;
            return false;
        }

        const auto a_t = transposed(a_k);
        const auto b_t = transposed(b_k);

        const auto p_a = p_next * a_k;
        const auto p_b = p_next * b_k;

        // H = R + B^T * P_next * B
        const auto h = r_k + b_t * p_b;

        // G = B^T * P_next * A
        const auto g = b_t * p_a;

        // H * K = G
        if (!solve_spd(h, g, k[stage], tolerance)) {
            set_zero(k[stage]);
            failed_stage = stage;
            return false;
        }

        // P = Q + A^T * P_next * A - G^T * K
        p[stage] = q_k + a_t * p_a - transposed(g) * k[stage];

        symmetrize(p[stage]);

        if (!is_finite(k[stage]) ||
            !is_finite(p[stage])) {
            set_zero(k[stage]);
            set_zero(p[stage]);
            failed_stage = stage;
            return false;
        }
    }

    failed_stage = horizon;
    return true;
}

template <std::size_t States, std::size_t Inputs, std::floating_point T>
[[nodiscard]] constexpr bool tvlqr_discrete(
    std::span<const Mat<States, States, T>> a,
    std::span<const Mat<States, Inputs, T>> b,
    const Mat<States, States, T>& q_weight,
    const Mat<Inputs, Inputs, T>& r_weight,
    const Mat<States, States, T>& q_terminal,
    std::span<Mat<Inputs, States, T>> k,
    std::span<Mat<States, States, T>> p,
    std::size_t& failed_stage,
    T tolerance = default_tolerance<T>() * T{100}
) noexcept {
    const std::size_t horizon = a.size();

    // Required dimensions:
    //
    // A, B, K: horizon elements
    // P:       horizon + 1 elements
    if (horizon == 0 ||
        b.size() != horizon ||
        k.size() != horizon ||
        p.size() != horizon + 1) {
        failed_stage = horizon;
        return false;
    }

    if (!is_finite(q_terminal) ||
        !is_finite(q_weight) ||
        !is_finite(r_weight)) {
        failed_stage = horizon;
        return false;
    }

    p[horizon] = q_terminal;
    symmetrize(p[horizon]);

    for (std::size_t reverse = horizon; reverse > 0; --reverse) {
        const std::size_t stage = reverse - 1;

        const auto& a_k = a[stage];
        const auto& b_k = b[stage];
        const auto& p_next = p[stage + 1];

        if (!is_finite(a_k) ||
            !is_finite(b_k) ||
            !is_finite(p_next)) {
            failed_stage = stage;
            return false;
        }

        const auto a_t = transposed(a_k);
        const auto b_t = transposed(b_k);

        const auto p_a = p_next * a_k;
        const auto p_b = p_next * b_k;

        // H = R + B^T * P_next * B
        const auto h = r_weight + b_t * p_b;

        // G = B^T * P_next * A
        const auto g = b_t * p_a;

        // H * K = G
        if (!solve_spd(h, g, k[stage], tolerance)) {
            set_zero(k[stage]);
            failed_stage = stage;
            return false;
        }

        // P = Q + A^T * P_next * A - G^T * K
        p[stage] = q_weight + a_t * p_a - transposed(g) * k[stage];

        symmetrize(p[stage]);

        if (!is_finite(k[stage]) ||
            !is_finite(p[stage])) {
            set_zero(k[stage]);
            set_zero(p[stage]);
            failed_stage = stage;
            return false;
        }
    }

    failed_stage = horizon;
    return true;
}

} // namespace simkit::control