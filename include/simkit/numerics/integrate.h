#pragma once

#include "simkit/core/model_concepts.h"
#include "simkit/numerics/dopri45.h"
#include "simkit/numerics/explicit_euler.h"
#include "simkit/numerics/implicit_euler.h"
#include "simkit/numerics/rk3.h"
#include "simkit/numerics/rk4.h"
#include "simkit/numerics/rk5.h"
#include "simkit/numerics/solver_config.h"

#include <stdexcept>
#include <string>

namespace simkit {

// -----------------------------------------------------------------------------
// integrate
//
// Integrates one DynamicModel step according to SolverConfig.
// Currently supported:
//   - FixedStep + RK4
// -----------------------------------------------------------------------------

template <DynamicModel M>
void integrate(
    M& model,
    double t,
    double dt,
    const typename M::Input& input,
    const SolverConfig& solverConfig
) {
    switch (solverConfig.kind) {
        case SolverKind::ExplicitEuler:
            integrate_explicit_euler(model, t, dt, input);
            break;
        case SolverKind::ImplicitEuler: {
            const auto result = integrate_implicit_euler(model, t, dt, input, solverConfig);

            if (!result.converged) {
                throw std::runtime_error(
                    "Implicit Euler solver failed to converge after "
                    + std::to_string(result.iterations)
                    + " iterations."
                );
            }
            break;
        }
        
        case SolverKind::RK3:
            integrate_rk3(model, t, dt, input);
            break;
        
        case SolverKind::RK4:
            integrate_rk4(model, t, dt, input);
            break;
        
        case SolverKind::RK5:
            integrate_rk5(model, t, dt, input);
            break;

        case SolverKind::DormandPrince45:
            integrate_dopri45(model, t, dt, input, solverConfig);
            break;
    }
}

} // namespace simkit