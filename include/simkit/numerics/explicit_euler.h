#pragma once

#include "simkit/core/model_concepts.h"
#include "simkit/numerics/solver_config.h"
#include "simkit/math/vec.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <tuple>

namespace simkit {

// -----------------------------------------------------------------------------
// Explicit Euler
//
//   x_next = x + dt * f(t, x, u)
//
// Assumption:
//   input is held constant during [t, t + dt].
// -----------------------------------------------------------------------------

template <VecAnyReadable State, typename Dynamics>
    requires VecAnyWritable<State>
void explicit_euler_step(
    Dynamics&& dynamics,
    double t,
    double dt,
    const State& x,
    State& x_next
) {
    State dx{};

    dynamics(t, x, dx);

    x_next = x + dt * dx;
}

template <VecAnyReadable State, typename Dynamics>
    requires VecAnyWritable<State>
[[nodiscard]] constexpr State explicit_euler_step(
    Dynamics&& dynamics,
    double t,
    double dt,
    const State& x
) {
    State x_next{};
    explicit_euler_step(dynamics, t, dt, x, x_next);
    return x_next;
}

template <DynamicModel M>
void explicit_euler_step(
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

    explicit_euler_step(
        dynamics,
        t,
        dt,
        x,
        x_next
    );
}

template <DynamicModel M>
void integrate_explicit_euler(
    M& model,
    double t,
    double dt,
    const typename M::Input& input
) {
    typename M::State x_next{};

    explicit_euler_step(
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