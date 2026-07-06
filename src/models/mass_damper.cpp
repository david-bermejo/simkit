#include "simkit/models/mass_damper.h"

namespace simkit {

// -----------------------------------------------------------------------------
// MassDamperForce
// -----------------------------------------------------------------------------

void MassDamperForce::evaluate(
    double t,
    const Input& /* input */,
    Output& output
) const noexcept {
    output.force = (t < 5.0) ? 1.0 : 0.0;
}

// -----------------------------------------------------------------------------
// MassDamper
// -----------------------------------------------------------------------------

MassDamper::MassDamper(const Params& params) noexcept
    : params_{params}
{}

void MassDamper::dynamics(
    double /*t*/,
    const State& x,
    const Input& input,
    State& dx
) const noexcept {
    const double velocity = x[1];

    dx[0] = velocity;
    dx[1] = (input.force - params_.damping * velocity) / params_.mass;
}

void MassDamper::output(
    double /*t*/,
    const State& x,
    Output& output
) const noexcept {
    output.position = x[0];
    output.velocity = x[1];
}

// -----------------------------------------------------------------------------
// MassDamperSubsystem
// -----------------------------------------------------------------------------

void MassDamperSubsystem::step(
    double t,
    double dt,
    const Input& /*input*/,
    Output& output,
    const SolverConfig& solverConfig
) {
    MassDamperForce::Input forceInput{};
    MassDamperForce::Output forceOutput{};

    executeModel(
        models_.force,
        t,
        dt,
        forceInput,
        forceOutput,
        solverConfig
    );

    MassDamper::Input plantInput{
        .force = forceOutput.force
    };

    executeModel(
        models_.plant,
        t,
        dt,
        plantInput,
        output,
        solverConfig
    );
}

// -----------------------------------------------------------------------------
// MassDamperSystem
// -----------------------------------------------------------------------------

void MassDamperSystem::step(
    double t,
    double dt,
    const Input& /*input*/
) {
    MassDamperForce::Input forceInput{};
    MassDamperForce::Output forceOutput{};

    executeModel(
        models_.force,
        t,
        dt,
        forceInput,
        forceOutput,
        config().solver
    );

    MassDamper::Input plantInput{
        .force = forceOutput.force
    };

    MassDamper::Output plantOutput{};

    executeModel(
        models_.plant,
        t,
        dt,
        plantInput,
        plantOutput,
        config().solver
    );
}

void MassDamperSystem::output(
    double t,
    Output& output
) const noexcept {
    models_.plant.output(
        t,
        models_.plant.state(),
        output
    );
}

} // namespace simkit