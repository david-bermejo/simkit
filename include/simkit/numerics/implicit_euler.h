#pragma once

#include "simkit/core/model_concepts.h"
#include "simkit/numerics/solver_config.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <tuple>

namespace simkit {

// -----------------------------------------------------------------------------
// Implicit Euler
//
//   x_next = x + dt * f(t + dt, x_next, u)
//
// This implementation uses fixed-point iteration:
//
//   x_next^(k+1) = x + dt * f(t + dt, x_next^k, u)
//
// This is simple and dependency-free, but not a robust stiff solver.
// -----------------------------------------------------------------------------

struct ImplicitEulerResult {
    bool converged = false;
    std::size_t iterations = 0;
};

template <VecAnyReadable State>
double implicit_euler_iteration_error(
    const State& previous,
    const State& current,
    double absoluteTolerance,
    double relativeTolerance
) {
    constexpr std::size_t N = vec_size_v<State>;

    double max_error = 0.0;

    for (std::size_t i = 0; i < N; ++i) {
        const double scale =
            absoluteTolerance
            + relativeTolerance * std::max(
                std::abs(previous[i]),
                std::abs(current[i])
            );

        const double error = std::abs(current[i] - previous[i]) / scale;

        max_error = std::max(max_error, error);
    }

    return max_error;
}

template <VecAnyReadable State, typename Dynamics>
    requires VecAnyWritable<State>
ImplicitEulerResult implicit_euler_step(
    Dynamics&& dynamics,
    double t,
    double dt,
    const State& x,
    State& x_next,
    const SolverConfig& config
) {
    State dx{};
    State candidate{};

    // Initial guess: explicit Euler.
    dynamics(t, x, dx);

    x_next = x + dt * dx;

    for (std::size_t iter = 0; iter < config.maxIterations; ++iter) {
        dynamics(t + dt, x_next, dx);

        candidate = x + dt * dx;

        const double error = implicit_euler_iteration_error(
            x_next,
            candidate,
            config.absoluteTolerance,
            config.relativeTolerance
        );

        x_next = candidate;

        if (error <= 1.0) {
            return ImplicitEulerResult{
                .converged = true,
                .iterations = iter + 1
            };
        }
    }

    return ImplicitEulerResult{
        .converged = false,
        .iterations = config.maxIterations
    };
}

template <VecAnyReadable State, typename Dynamics>
    requires VecAnyWritable<State>
[[nodiscard]] constexpr State implicit_euler_step(
    Dynamics&& dynamics,
    double t,
    double dt,
    const State& x,
    const SolverConfig& config
) {
    State x_next{};
    implicit_euler_step(dynamics, t, dt, x, x_next, config);
    return x_next;
}

template <DynamicModel M>
ImplicitEulerResult implicit_euler_step(
    const M& model,
    double t,
    double dt,
    const typename M::State& x,
    const typename M::Input& input,
    typename M::State& x_next,
    const SolverConfig& config
) {
    auto dynamics = [&model, &input](
        double tau,
        const typename M::State& x_eval,
        typename M::State& dx
    ) {
        model.dynamics(tau, x_eval, input, dx);
    };

    return implicit_euler_step(
        dynamics,
        t,
        dt,
        x,
        x_next,
        config
    );
}

template <DynamicModel M>
ImplicitEulerResult integrate_implicit_euler(
    M& model,
    double t,
    double dt,
    const typename M::Input& input,
    const SolverConfig& config
) {
    typename M::State x_next{};

    const auto result = implicit_euler_step(
        model,
        t,
        dt,
        model.state(),
        input,
        x_next,
        config
    );

    model.state() = x_next;

    return result;
}

} // namespace simkit