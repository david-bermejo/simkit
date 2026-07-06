#pragma once

#include "simkit/core/model_concepts.h"

#include <cstddef>
#include <tuple>

namespace simkit {

// -----------------------------------------------------------------------------
// RK4
//
// Classical fourth-order Runge-Kutta:
//
//   k1 = f(t, x)
//   k2 = f(t + dt/2, x + dt/2 k1)
//   k3 = f(t + dt/2, x + dt/2 k2)
//   k4 = f(t + dt,   x + dt k3)
//
//   x_next = x + dt/6 * (k1 + 2 k2 + 2 k3 + k4)
//
// Assumption:
//   input is held constant during [t, t + dt].
// -----------------------------------------------------------------------------

template <typename State, typename Dynamics>
void rk4_step(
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
    State x_tmp{};

    dynamics(t, x, k1);

    for (std::size_t i = 0; i < N; ++i) {
        x_tmp[i] = x[i] + 0.5 * dt * k1[i];
    }

    dynamics(t + 0.5 * dt, x_tmp, k2);

    for (std::size_t i = 0; i < N; ++i) {
        x_tmp[i] = x[i] + 0.5 * dt * k2[i];
    }

    dynamics(t + 0.5 * dt, x_tmp, k3);

    for (std::size_t i = 0; i < N; ++i) {
        x_tmp[i] = x[i] + dt * k3[i];
    }

    dynamics(t + dt, x_tmp, k4);

    for (std::size_t i = 0; i < N; ++i) {
        x_next[i] = x[i]
            + (dt / 6.0) * (
                k1[i]
              + 2.0 * k2[i]
              + 2.0 * k3[i]
              + k4[i]
            );
    }
}

template <DynamicModel M>
void rk4_step(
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

    rk4_step(
        dynamics,
        t,
        dt,
        x,
        x_next
    );
}

template <DynamicModel M>
void integrate_rk4(
    M& model,
    double t,
    double dt,
    const typename M::Input& input
) {
    typename M::State x_next{};

    rk4_step(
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