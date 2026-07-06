#pragma once

#include <cstddef>

namespace simkit {

// -----------------------------------------------------------------------------
// Solver configuration
// -----------------------------------------------------------------------------

enum class SolverKind {
    ExplicitEuler,
    ImplicitEuler,
    RK3,
    RK4,
    RK5,
    DormandPrince45
};

enum class SolverStepMode {
    FixedStep,
    AdaptiveStep
};

struct SolverConfig {
    SolverKind kind = SolverKind::RK4;
    SolverStepMode stepMode = SolverStepMode::FixedStep;

    // Used for fixed-step solvers
    double fixedStep = 0.01;

    // Used for adaptive solvers
    double relativeTolerance = 1.0e-6;
    double absoluteTolerance = 1.0e-9;

    double minStep = 1.0e-8;
    double maxStep = 1.0;

    double safetyFactor = 0.9;
    double minScale = 0.2;
    double maxScale = 5.0;

    std::size_t maxIterations = 20;
};

} // namespace simkit