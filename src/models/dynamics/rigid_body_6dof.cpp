#include "simkit/models/dynamics/rigid_body_6dof.h"

#include <cmath>
#include <stdexcept>

#ifndef SIMKIT_ENABLE_RUNTIME_CHECKS
#define SIMKIT_ENABLE_RUNTIME_CHECKS 1
#endif

namespace simkit {

// -----------------------------------------------------------------------------
// Params
// -----------------------------------------------------------------------------

void RigidBody6Dof::Params::validate(
    double tolerance
) const {
    if (!std::isfinite(mass) || mass <= 0.0) {
        throw std::runtime_error{
            "RigidBody6Dof: mass must be positive and finite."
        };
    }

    if (!is_finite(position_I_init) ||
        !is_finite(velocity_I_init) ||
        !is_finite(attitude_BI_init) ||
        !is_finite(angularVelocity_B_init)) {
        throw std::runtime_error{
            "RigidBody6Dof: initial state contains non-finite values."
        };
    }

    if (!is_normalizable(attitude_BI_init, tolerance)) {
        throw std::runtime_error{
            "RigidBody6Dof: initial attitude quaternion is not normalizable."
        };
    }

    if (!is_symmetric_positive_definite(inertia_B, tolerance)) {
        throw std::runtime_error{
            "RigidBody6Dof: inertia matrix must be symmetric positive definite."
        };
    }
}

// -----------------------------------------------------------------------------
// Construction / configuration
// -----------------------------------------------------------------------------

RigidBody6Dof::RigidBody6Dof() {
    setParams(Params{});
}

RigidBody6Dof::RigidBody6Dof(
    const Params& params
) {
    setParams(params);
}

const RigidBody6Dof::Params& RigidBody6Dof::params() const noexcept {
    return params_;
}

void RigidBody6Dof::setParams(
    const Params& params
) {
    params.validate();

    params_ = params;

    // Store normalized initial attitude.
    (void)normalize(params_.attitude_BI_init);

    // Cache inverse inertia for fast dynamics evaluation.
    inertia_B_inv_ = inverse(params_.inertia_B);

    initializeState();
}

// -----------------------------------------------------------------------------
// Dynamics / output
// -----------------------------------------------------------------------------

void RigidBody6Dof::dynamics(
    double t,
    const State& x,
    const Input& input,
    State& dx
) const {
    (void)t;

    const auto v_I = velocityView(x);
    const auto q_BI_raw = attitudeView(x);
    const auto omega_B = angularVelocityView(x);

#if SIMKIT_ENABLE_RUNTIME_CHECKS
    const auto r_I = positionView(x);

    if (!is_finite(r_I) ||
        !is_finite(v_I) ||
        !is_finite(q_BI_raw) ||
        !is_finite(omega_B) ||
        !is_finite(input.force_B) ||
        !is_finite(input.moment_B) ||
        !is_finite(input.acceleration_I)) {
        throw std::runtime_error{
            "RigidBody6Dof::dynamics(): non-finite state or input."
        };
    }
#endif

    if (!is_normalizable(q_BI_raw)) {
        throw std::runtime_error{
            "RigidBody6Dof::dynamics(): attitude quaternion is not normalizable."
        };
    }

    auto r_dot_I = positionView(dx);
    auto v_dot_I = velocityView(dx);
    auto q_dot_BI = attitudeView(dx);
    auto omega_dot_B = angularVelocityView(dx);

    Quat q_BI{q_BI_raw};
    (void)normalize(q_BI);

    // r_dot_I = v_I
    r_dot_I = v_I;

    // v_dot_I = R_BI(q) * F_B / m + a_I
    v_dot_I =
        rotate(q_BI, input.force_B) / params_.mass
      + input.acceleration_I;

    // q_dot_BI = 0.5 * q_BI ⊗ [0, omega_B]
    derivative_body_rates(q_BI, omega_B, q_dot_BI);

    // I_B * omega_dot_B = M - omega x (I_B * omega_B)
    omega_dot_B =
        inertia_B_inv_
      * (input.moment_B - cross(
            omega_B,
            params_.inertia_B * omega_B
        ));
}

void RigidBody6Dof::output(
    double /* t */,
    const State& x,
    Output& output
) const {
    const auto q_BI_raw = attitudeView(x);

    output.position_I = positionView(x);
    output.velocity_I = velocityView(x);

    output.attitude_BI = q_BI_raw;
    if (!normalize(output.attitude_BI)) {
        throw std::runtime_error{
            "RigidBody6Dof::output(): attitude quaternion is not normalizable."
        };
    }

    output.angularVelocity_B = angularVelocityView(x);
}

void RigidBody6Dof::normalizeState() {
    auto q_BI = attitudeView(state());

    if (!normalize(q_BI)) {
        throw std::runtime_error{
            "RigidBody6Dof::normalizeState(): attitude quaternion is not normalizable."
        };
    }
}

// -----------------------------------------------------------------------------
// State views
// -----------------------------------------------------------------------------

Vec3ConstView RigidBody6Dof::positionView(
    const State& x
) noexcept {
    return Vec3ConstView{x.data() + RX};
}

Vec3View RigidBody6Dof::positionView(
    State& x
) noexcept {
    return Vec3View{x.data() + RX};
}

Vec3ConstView RigidBody6Dof::velocityView(
    const State& x
) noexcept {
    return Vec3ConstView{x.data() + VX};
}

Vec3View RigidBody6Dof::velocityView(
    State& x
) noexcept {
    return Vec3View{x.data() + VX};
}

QuatConstView RigidBody6Dof::attitudeView(
    const State& x
) noexcept {
    return QuatConstView{x.data() + QW};
}

QuatView RigidBody6Dof::attitudeView(
    State& x
) noexcept {
    return QuatView{x.data() + QW};
}

Vec3ConstView RigidBody6Dof::angularVelocityView(
    const State& x
) noexcept {
    return Vec3ConstView{x.data() + WX};
}

Vec3View RigidBody6Dof::angularVelocityView(
    State& x
) noexcept {
    return Vec3View{x.data() + WX};
}

// -----------------------------------------------------------------------------
// Initialization
// -----------------------------------------------------------------------------

void RigidBody6Dof::initializeState() noexcept {
    auto& x = state();

    positionView(x) = params_.position_I_init;
    velocityView(x) = params_.velocity_I_init;
    attitudeView(x) = params_.attitude_BI_init;
    angularVelocityView(x) = params_.angularVelocity_B_init;
}

} // namespace simkit