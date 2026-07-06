#pragma once

#include "simkit/numerics/solver_config.h"

namespace simkit {

// -----------------------------------------------------------------------------
// SystemConfig
// -----------------------------------------------------------------------------

struct SystemConfig {
    double t0 = 0.0;
    double tf = 1.0;

    SolverConfig solver{};

    bool logInitialOutput = true;
    bool logFinalOutput = true;
};

} // namespace simkit