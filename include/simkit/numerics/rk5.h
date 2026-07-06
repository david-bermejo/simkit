#pragma once

#include "simkit/core/model_concepts.h"

#include <cstddef>
#include <tuple>

namespace simkit {

// -----------------------------------------------------------------------------
// Runge-Kutta 5
//
// Fixed-step fifth-order Cash-Karp method.
//
// This is not adaptive. It computes only the 5th-order solution.
// For adaptive 5(4), use Dormand-Prince 4/5 instead.
//
// Assumption:
//   input is held constant during [t, t + dt].
// -----------------------------------------------------------------------------

template <typename State, typename Dynamics>
void rk5_step(
    Dynamics&& dynamics,
    double t,
    double dt,
    const State& x,
    State& x_next
) {
    constexpr std::size_t N = std::tuple_size_v<State>;

    State k1{};
    State k2{};
    State k3{};
    State k4{};
    State k5{};
    State k6{};
    State x_tmp{};

    // k1
    dynamics(t, x, k1);

    // k2
    for (std::size_t i = 0; i < N; ++i) {
        x_tmp[i] = x[i] + dt * (1.0 / 5.0) * k1[i];
    }

    dynamics(t + dt * (1.0 / 5.0), x_tmp, k2);

    // k3
    for (std::size_t i = 0; i < N; ++i) {
        x_tmp[i] = x[i] + dt * (
            (3.0 / 40.0) * k1[i]
          + (9.0 / 40.0) * k2[i]
        );
    }

    dynamics(t + dt * (3.0 / 10.0), x_tmp, k3);

    // k4
    for (std::size_t i = 0; i < N; ++i) {
        x_tmp[i] = x[i] + dt * (
            (3.0 / 10.0) * k1[i]
          + (-9.0 / 10.0) * k2[i]
          + (6.0 / 5.0) * k3[i]
        );
    }

    dynamics(t + dt * (3.0 / 5.0), x_tmp, k4);

    // k5
    for (std::size_t i = 0; i < N; ++i) {
        x_tmp[i] = x[i] + dt * (
            (-11.0 / 54.0) * k1[i]
          + (5.0 / 2.0) * k2[i]
          + (-70.0 / 27.0) * k3[i]
          + (35.0 / 27.0) * k4[i]
        );
    }

    dynamics(t + dt, x_tmp, k5);

    // k6
    for (std::size_t i = 0; i < N; ++i) {
        x_tmp[i] = x[i] + dt * (
            (1631.0 / 55296.0) * k1[i]
          + (175.0 / 512.0) * k2[i]
          + (575.0 / 13824.0) * k3[i]
          + (44275.0 / 110592.0) * k4[i]
          + (253.0 / 4096.0) * k5[i]
        );
    }

    dynamics(t + dt * (7.0 / 8.0), x_tmp, k6);

    // 5th order solution
    for (std::size_t i = 0; i < N; ++i) {
        x_next[i] = x[i] + dt * (
            (37.0 / 378.0) * k1[i]
          + (250.0 / 621.0) * k3[i]
          + (125.0 / 594.0) * k4[i]
          + (512.0 / 1771.0) * k6[i]
        );
    }
}

template <DynamicModel M>
void rk5_step(
    const M& model,
    double t,
    double dt,
    const typename M::State& x,
    const typename M::Input& input,
    typename M::State& x_next
) {
    auto dynamics = [&model, &input](
        double tau,
        const typename M::State& x_eval,
        typename M::State& dx
    ) {
        model.dynamics(tau, x_eval, input, dx);
    };

    rk5_step(
        dynamics,
        t,
        dt,
        x,
        x_next
    );
}

template <DynamicModel M>
void integrate_rk5(
    M& model,
    double t,
    double dt,
    const typename M::Input& input
) {
    typename M::State x_next{};

    rk5_step(
        model,
        t,
        dt,
        model.state(),
        input,
        x_next
    );

    model.state() = x_next;
}

} // namespace simkit