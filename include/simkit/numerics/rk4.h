#pragma once

#include "simkit/core/model_concepts.h"
#include "simkit/math/vec.h"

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

template <VecAnyReadable State, typename Dynamics>
    requires VecAnyWritable<State>
void rk4_step(
    Dynamics&& dynamics,
    double t,
    double dt,
    const State& x,
    State& x_next
) {
    State k1{};
    State k2{};
    State k3{};
    State k4{};

    dynamics(t, x, k1);
    dynamics(t + 0.5 * dt, x + 0.5 * dt * k1, k2);
    dynamics(t + 0.5 * dt, x + 0.5 * dt * k2, k3);
    dynamics(t + dt,       x + dt * k3,       k4);

    x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

template <VecAnyReadable State, typename Dynamics>
    requires VecAnyWritable<State>
[[nodiscard]] constexpr State rk4_step(
    Dynamics&& dynamics,
    double t,
    double dt,
    const State& x
) {
    State x_next{};
    rk4_step(dynamics, t, dt, x, x_next);
    return x_next;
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

    rk4_step(dynamics, t, dt, x, x_next);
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