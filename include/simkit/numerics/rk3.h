#pragma once

#include "simkit/core/model_concepts.h"
#include "simkit/math/vec.h"

namespace simkit {

// -----------------------------------------------------------------------------
// Runge-Kutta 3
//
// Classic third-order Kutta method:
//
//   k1 = f(t, x)
//   k2 = f(t + dt/2, x + dt/2 k1)
//   k3 = f(t + dt,   x - dt k1 + 2 dt k2)
//
//   x_next = x + dt/6 * (k1 + 4 k2 + k3)
//
// Assumption:
//   input is held constant during [t, t + dt].
// -----------------------------------------------------------------------------

template <VecAnyReadable State, typename Dynamics>
    requires VecAnyWritable<State>
void rk3_step(
    Dynamics&& dynamics,
    double t,
    double dt,
    const State& x,
    State& x_next
) {
    State k1{};
    State k2{};
    State k3{};

    dynamics(t, x, k1);
    dynamics(t + 0.5 * dt, x + 0.5 * dt * k1, k2);
    dynamics(t + dt, x + dt * (-k1 + 2.0 * k2), k3);

    x_next = x + (dt / 6.0) * (k1 + 4.0 * k2 + k3);
}

template <VecAnyReadable State, typename Dynamics>
    requires VecAnyWritable<State>
[[nodiscard]] constexpr State rk3_step(
    Dynamics&& dynamics,
    double t,
    double dt,
    const State& x
) {
    State x_next{};
    rk3_step(dynamics, t, dt, x, x_next);
    return x_next;
}

template <DynamicModel M>
void rk3_step(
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

    rk3_step(
        dynamics,
        t,
        dt,
        x,
        x_next
    );
}

template <DynamicModel M>
void integrate_rk3(
    M& model,
    double t,
    double dt,
    const typename M::Input& input
) {
    typename M::State x_next{};

    rk3_step(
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