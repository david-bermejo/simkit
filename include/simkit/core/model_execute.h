#pragma once

#include "simkit/core/model_concepts.h"
#include "simkit/numerics/integrate.h"
#include "simkit/numerics/solver_config.h"

#include <algorithm>
#include <stdexcept>

namespace simkit {

// -----------------------------------------------------------------------------
// HasSolverConfig
// -----------------------------------------------------------------------------

template <typename M>
concept HasSolverConfig =
    requires(const M& model) {
        { model.solverConfig() } -> std::same_as<const SolverConfig&>;
    };

template <typename M>
const SolverConfig& solverConfigOf(
    const M& model,
    const SolverConfig& systemSolverConfig
) noexcept {
    if constexpr (HasSolverConfig<M>) {
        return model.solverConfig();
    } else {
        return systemSolverConfig;
    }
}

// -----------------------------------------------------------------------------
// executeDynamicModel
// -----------------------------------------------------------------------------

template <DynamicModel M>
void executeDynamicModel(
    M& model,
    double t,
    double dt,
    const typename M::Input& input,
    typename M::Output& output,
    const SolverConfig& systemSolverConfig
) {
    const SolverConfig& solverConfig = solverConfigOf(model, systemSolverConfig);

    if (solverConfig.stepMode != SolverStepMode::FixedStep) {
        throw std::logic_error{
            "AdaptiveStep solvers are not implemented yet."
        };
    }

    const double nominalStep =
        solverConfig.fixedStep > 0.0
            ? solverConfig.fixedStep
            : dt;

    if (nominalStep <= 0.0) {
        throw std::logic_error{
            "Fixed-step solver requires a positive fixedStep."
        };
    }

    double elapsed = 0.0;

    while (elapsed < dt) {
        const double remaining = dt - elapsed;
        const double h = std::min(nominalStep, remaining);

        integrate(
            model,
            t + elapsed,
            h,
            input,
            solverConfig
        );

        elapsed += h;
    }

    model.output(
        t + dt,
        model.state(),
        output
    );
}

// -----------------------------------------------------------------------------
// executeModel
// -----------------------------------------------------------------------------

template <UnambiguousModel M>
void executeModel(
    M& model,
    double t,
    double dt,
    const typename M::Input& input,
    typename M::Output& output,
    const SolverConfig& systemSolverConfig
) {
    if constexpr (DynamicModel<M>) {
        executeDynamicModel(
            model,
            t,
            dt,
            input,
            output,
            systemSolverConfig
        );
    } else if constexpr (DiscreteModel<M>) {
        model.update(
            t,
            dt,
            input,
            output
        );
    } else if constexpr (AlgebraicModel<M>) {
        model.evaluate(
            t,
            input,
            output
        );
    } else if constexpr (Subsystem<M>) {
        model.step(
            t,
            dt,
            input,
            output,
            systemSolverConfig
        );
    }
}

} // namespace simkit