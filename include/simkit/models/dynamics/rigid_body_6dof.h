#pragma once

#ifndef SIMKIT_ENABLE_RUNTIME_CHECKS
#define SIMKIT_ENABLE_RUNTIME_CHECKS 1
#endif

#include "simkit/core/model_base.h"
#include "simkit/math/vec.h"
#include "simkit/math/mat.h"
#include "simkit/math/quat.h"

#include <cmath>
#include <cstddef>

namespace simkit {

// -----------------------------------------------------------------------------
// RigidBody6Dof
//
// 6-DoF rigid body model with full inertia matrix.
//
// State layout:
//   x[0:2]    r_I       position, inertial frame
//   x[3:5]    v_I       velocity, inertial frame
//   x[6:9]    q_BI      attitude quaternion, body -> inertial, scalar first
//   x[10:12]  omega_B   angular velocity of body wrt inertial, expressed in body
//
// Dynamics:
//   r_dot_I      = v_I
//   v_dot_I      = R_BI(q) * F_B / m + a_I
//   q_dot_BI     = 0.5 * q_BI ⊗ [0, omega_B]
//   I_B*w_dot_B  = M_B - omega_B x (I_B * omega_B)
//
// Assumptions:
//   - Constant mass.
//   - Full constant inertia matrix expressed in body frame.
//   - Force and moment input are expressed in body frame.
//   - External acceleration is expressed in inertial frame.
// -----------------------------------------------------------------------------

class RigidBody6Dof :
    public DynamicModelBase<RigidBody6Dof, 13> {
public:
    enum StateIndex : std::size_t {
        RX = 0,
        RY = 1,
        RZ = 2,

        VX = 3,
        VY = 4,
        VZ = 5,

        QW = 6,
        QX = 7,
        QY = 8,
        QZ = 9,

        WX = 10,
        WY = 11,
        WZ = 12
    };

    struct Input {
        Vec3 force_B{};
        Vec3 moment_B{};

        // External acceleration resolved in inertial frame.
        // Useful for gravity/environment acceleration.
        Vec3 acceleration_I{};
    };

    struct Output {
        Vec3 position_I{};
        Vec3 velocity_I{};

        Quat attitude_BI{Quat::identity()};

        Vec3 angularVelocity_B{};
    };

    struct Params {
        double mass = 1.0;

        Vec3 position_I_init{};
        Vec3 velocity_I_init{};
        Quat attitude_BI_init{Quat::identity()};
        Vec3 angularVelocity_B_init{};

        // Full inertia matrix expressed in body axes.
        //
        // Must be symmetric positive definite.
        Mat3 inertia_B{Mat3::identity()};

        void validate(
            double tolerance = default_tolerance<double>()
        ) const;
    };

    RigidBody6Dof();

    explicit RigidBody6Dof(const Params& params);

    const Params& params() const noexcept;

    void setParams(const Params& params);

    void dynamics(
        double t,
        const State& x,
        const Input& input,
        State& dx
    ) const;

    void output(
        double t,
        const State& x,
        Output& output
    ) const;

    void normalizeState();

private:
    static Vec3ConstView positionView(const State& x) noexcept;
    static Vec3View positionView(State& x) noexcept;

    static Vec3ConstView velocityView(const State& x) noexcept;
    static Vec3View velocityView(State& x) noexcept;

    static QuatConstView attitudeView(const State& x) noexcept;
    static QuatView attitudeView(State& x) noexcept;

    static Vec3ConstView angularVelocityView(const State& x) noexcept;
    static Vec3View angularVelocityView(State& x) noexcept;

    void initializeState() noexcept;

private:
    Params params_{};
    Mat3 inertia_B_inv_{Mat3::identity()};
};

} // namespace simkit