#pragma once

#include "simkit/core/model_base.h"
#include "simkit/core/model_concepts.h"
#include "simkit/numerics/rk4.h"
#include "simkit/core/model_execute.h"
#include "simkit/models/mass_damper.h"
#include "simkit/simulation/system_base.h"

#include <array>

namespace simkit {

class MassDamperForce :
    public AlgebraicModelBase<MassDamperForce> {
public:
    struct Input {};

    struct Output {
        double force = 0.0;
    };

    MassDamperForce() noexcept
        : AlgebraicModelBase{SampleTime::fixed(0.1)}
    {}

    void evaluate(
        double t,
        const Input& input,
        Output& output
    ) const noexcept;
};

// -----------------------------------------------------------------------------
// MassDamper
//
// Dynamics:
//   x_dot = v
//   v_dot = (F - c*v) / m
//
// State:
//   x[0] = position
//   x[1] = velocity
// -----------------------------------------------------------------------------

class MassDamper :
    public DynamicModelBase<MassDamper, 2> {
public:
    struct Input {
        double force = 0.0;
    };

    struct Output {
        double position = 0.0;
        double velocity = 0.0;
    };

    struct Params {
        double mass = 1.0;
        double damping = 0.1;
    };

    MassDamper() = default;
    explicit MassDamper(const Params& params) noexcept;

    const Params& params() const noexcept {
        return params_;
    }

    Params& params() noexcept {
        return params_;
    }

    void dynamics(double t, const State& x, const Input& input, State& dx) const noexcept;
    void output(double t, const State& x, Output& output) const noexcept;

private:
    Params params_{};
};

class MassDamperSubsystem :
    public SubsystemBase<MassDamperSubsystem> {
public:
    struct Input {};

    using Output = MassDamper::Output;

    struct Params {
        MassDamper::Params plant{};
        double samplePeriod = 0.1;
    };

    struct Models {
        MassDamperForce force{};
        MassDamper plant{};
    };

    MassDamperSubsystem() noexcept
        : SubsystemBase{SampleTime::fixed(0.1)}
    {}

    explicit MassDamperSubsystem(const Params& params) noexcept
        : SubsystemBase{SampleTime::fixed(params.samplePeriod)}
        , models_{MassDamperForce{}, MassDamper{params.plant}}
    {}

    Models& models() noexcept {
        return models_;
    }

    const Models& models() const noexcept {
        return models_;
    }

    MassDamperForce& forceModel() noexcept {
        return models_.force;
    }

    const MassDamperForce& forceModel() const noexcept {
        return models_.force;
    }

    MassDamper& plant() noexcept {
        return models_.plant;
    }

    const MassDamper& plant() const noexcept {
        return models_.plant;
    }

    void step(
        double t,
        double dt,
        const Input& input,
        Output& output,
        const SolverConfig& solverConfig
    );

private:
    Models models_{};
};

// -----------------------------------------------------------------------------
// MassDamperSystem
//
// Root executable system:
//
//   MassDamperForce -> MassDamper
// -----------------------------------------------------------------------------

class MassDamperSystem :
    public SystemBase<MassDamperSystem> {
public:
    struct Input {};

    using Output = MassDamper::Output;

    struct Models {
        MassDamperForce force{};
        MassDamper plant{};
    };

    MassDamperSystem() = default;

    explicit MassDamperSystem(const SystemConfig& config) noexcept
        : SystemBase{config}
    {}

    Models& models() noexcept {
        return models_;
    }

    const Models& models() const noexcept {
        return models_;
    }

    MassDamperForce& forceModel() noexcept {
        return models_.force;
    }

    const MassDamperForce& forceModel() const noexcept {
        return models_.force;
    }

    MassDamper& plant() noexcept {
        return models_.plant;
    }

    const MassDamper& plant() const noexcept {
        return models_.plant;
    }

    void step(
        double t,
        double dt,
        const Input& input
    );

    void output(
        double t,
        Output& output
    ) const noexcept;

private:
    Models models_{};
};

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

static_assert(AlgebraicModel<MassDamperForce>);
static_assert(UnambiguousModel<MassDamperForce>);

static_assert(DynamicModel<MassDamper>);
static_assert(UnambiguousModel<MassDamper>);

static_assert(Subsystem<MassDamperSubsystem>);
static_assert(UnambiguousModel<MassDamperSubsystem>);

} // namespace simkit