#pragma once

#include "simkit/core/model_concepts.h"
#include "simkit/numerics/solver_config.h"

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

template <typename State, typename Dynamics>
void explicit_euler_step(
    Dynamics&& dynamics,
    double t,
    double dt,
    const State& x,
    State& x_next
) {
    constexpr std::size_t N = std::tuple_size_v<State>;

    State dx{};

    dynamics(t, x, dx);

    for (std::size_t i = 0; i < N; ++i) {
        x_next[i] = x[i] + dt * dx[i];
    }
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