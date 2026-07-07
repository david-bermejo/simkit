#pragma once

#include "simkit/core/model_concepts.h"
#include "simkit/numerics/integrate.h"
#include "simkit/numerics/solver_config.h"

#include <algorithm>
#include <stdexcept>

namespace simkit {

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
        integrate(
            model,
            t,
            dt,
            input,
            systemSolverConfig
        );

        model.output(
            t + dt,
            model.state(),
            output
        );
    } else if constexpr (DiscreteModel<M>) {
        (void)systemSolverConfig;

        model.update(
            t,
            dt,
            input,
            output
        );
    } else if constexpr (AlgebraicModel<M>) {
        (void)dt;
        (void)systemSolverConfig;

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