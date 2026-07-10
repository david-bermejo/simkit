#pragma once

#include "simkit/core/model_concepts.h"
#include "simkit/numerics/solver_config.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <tuple>

namespace simkit {

// -----------------------------------------------------------------------------
// Dormand-Prince 4/5 result
// -----------------------------------------------------------------------------

struct Dopri45StepResult {
    double errorNorm = 0.0;
};

struct Dopri45AdaptiveResult {
    bool reachedEnd = false;
    std::size_t acceptedSteps = 0;
    std::size_t rejectedSteps = 0;
    double lastStep = 0.0;
};

// -----------------------------------------------------------------------------
// Error norm
// -----------------------------------------------------------------------------

template <VecAnyReadable State>
double dopri45_error_norm(
    const State& x,
    const State& x_next,
    const State& error,
    double absoluteTolerance,
    double relativeTolerance
) {
    constexpr std::size_t N = vec_size_v<State>;

    double sum = 0.0;

    for (std::size_t i = 0; i < N; ++i) {
        const double scale =
            absoluteTolerance
            + relativeTolerance * std::max(
                std::abs(x[i]),
                std::abs(x_next[i])
            );

        const double normalized_error = error[i] / scale;

        sum += normalized_error * normalized_error;
    }

    return std::sqrt(sum / static_cast<double>(N));
}

// -----------------------------------------------------------------------------
// dopri45_step
//
// Computes one Dormand-Prince 5(4) step.
//
// Outputs:
//   x_next = 5th order solution
//   error  = x_5 - x_4
// -----------------------------------------------------------------------------

template <VecAnyReadable State, typename Dynamics>
    requires VecAnyWritable<State>
Dopri45StepResult dopri45_step(
    Dynamics&& dynamics,
    double t,
    double dt,
    const State& x,
    State& x_next,
    State& error,
    const SolverConfig& config
) {
    State k1{};
    State k2{};
    State k3{};
    State k4{};
    State k5{};
    State k6{};
    State k7{};
    State x_tmp{};

    // k1
    dynamics(t, x, k1);

    // k2
    x_tmp = x + dt * (1.0 / 5.0) * k1;

    dynamics(t + dt * (1.0 / 5.0), x_tmp, k2);

    // k3
    x_tmp = x + dt * (
        (3.0 / 40.0) * k1
      + (9.0 / 40.0) * k2
    );

    dynamics(t + dt * (3.0 / 10.0), x_tmp, k3);

    // k4
    x_tmp = x + dt * (
        (44.0 / 45.0) * k1
      + (-56.0 / 15.0) * k2
      + (32.0 / 9.0) * k3
    );

    dynamics(t + dt * (4.0 / 5.0), x_tmp, k4);

    // k5
    x_tmp = x + dt * (
        (19372.0 / 6561.0) * k1
      + (-25360.0 / 2187.0) * k2
      + (64448.0 / 6561.0) * k3
      + (-212.0 / 729.0) * k4
    );

    dynamics(t + dt * (8.0 / 9.0), x_tmp, k5);

    // k6
    x_tmp = x + dt * (
        (9017.0 / 3168.0) * k1
      + (-355.0 / 33.0) * k2
      + (46732.0 / 5247.0) * k3
      + (49.0 / 176.0) * k4
      + (-5103.0 / 18656.0) * k5
    );

    dynamics(t + dt, x_tmp, k6);

    // k7
    x_tmp = x + dt * (
        (35.0 / 384.0) * k1
      + (500.0 / 1113.0) * k3
      + (125.0 / 192.0) * k4
      + (-2187.0 / 6784.0) * k5
      + (11.0 / 84.0) * k6
    );

    dynamics(t + dt, x_tmp, k7);

    // 5th order solution
    x_next = x + dt * (
        (35.0 / 384.0) * k1
      + (500.0 / 1113.0) * k3
      + (125.0 / 192.0) * k4
      + (-2187.0 / 6784.0) * k5
      + (11.0 / 84.0) * k6
    );

    // Error = x_5 - x_4
    error = dt * (
        (71.0 / 57600.0) * k1
      + (-71.0 / 16695.0) * k3
      + (71.0 / 1920.0) * k4
      + (-17253.0 / 339200.0) * k5
      + (22.0 / 525.0) * k6
      + (-1.0 / 40.0) * k7
    );

    const double errorNorm = dopri45_error_norm(
        x,
        x_next,
        error,
        config.absoluteTolerance,
        config.relativeTolerance
    );

    return Dopri45StepResult{
        .errorNorm = errorNorm
    };
}

template <DynamicModel M>
Dopri45StepResult dopri45_step(
    const M& model,
    double t,
    double dt,
    const typename M::State& x,
    const typename M::Input& input,
    typename M::State& x_next,
    typename M::State& error,
    const SolverConfig& config
) {
    auto dynamics = [&model, &input](
        double tau,
        const typename M::State& x_eval,
        typename M::State& dx
    ) {
        model.dynamics(tau, x_eval, input, dx);
    };

    return dopri45_step(
        dynamics,
        t,
        dt,
        x,
        x_next,
        error,
        config
    );
}

// -----------------------------------------------------------------------------
// Adaptive Dormand-Prince integration over [t, t + dt]
//
// This advances the internal model state to t + dt.
// -----------------------------------------------------------------------------

template <DynamicModel M>
Dopri45AdaptiveResult integrate_dopri45(
    M& model,
    double t,
    double dt,
    const typename M::Input& input,
    const SolverConfig& config
) {
    typename M::State x_next{};
    typename M::State error{};

    Dopri45AdaptiveResult result{};

    double elapsed = 0.0;
    double h = std::min(config.fixedStep, dt);

    if (h <= 0.0) {
        h = dt;
    }

    while (elapsed < dt) {
        const double remaining = dt - elapsed;

        h = std::min(h, remaining);
        h = std::max(h, config.minStep);
        h = std::min(h, config.maxStep);

        const auto stepResult = dopri45_step(
            model,
            t + elapsed,
            h,
            model.state(),
            input,
            x_next,
            error,
            config
        );

        const bool accept = stepResult.errorNorm <= 1.0 || h <= config.minStep;

        if (accept) {
            model.state() = x_next;
            elapsed += h;
            ++result.acceptedSteps;
            result.lastStep = h;
        } else {
            ++result.rejectedSteps;
        }

        double scale = config.maxScale;

        if (stepResult.errorNorm > 0.0) {
            // DOPRI5 local error behaves as O(h^5) for the embedded estimator.
            scale = config.safetyFactor * std::pow(1.0 / stepResult.errorNorm, 1.0 / 5.0);
            scale = std::clamp(scale, config.minScale, config.maxScale);
        }

        h *= scale;

        if (h < config.minStep && !accept) {
            h = config.minStep;
        }
    }

    result.reachedEnd = true;
    return result;
}

} // namespace simkit