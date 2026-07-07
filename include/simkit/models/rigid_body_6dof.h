#pragma once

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

        // Full inertia matrix expressed in body axes.
        //
        // For a physically valid rigid body this should be symmetric
        // positive definite.
        Mat3 inertia_B{Mat3::identity()};
    };

    RigidBody6Dof() noexcept {
        initializeState();
    }

    explicit RigidBody6Dof(const Params& params) noexcept
        : params_{params}
    {
        initializeState();
    }

    const Params& params() const noexcept {
        return params_;
    }

    Params& params() noexcept {
        return params_;
    }

    void setParams(const Params& params) noexcept {
        params_ = params;
    }

    void dynamics(
        double t,
        const State& x,
        const Input& input,
        State& dx
    ) const noexcept {
        (void)t;

        const auto v_I = velocityView(x);
        const auto q_BI_raw = attitudeView(x);
        const auto omega_B = angularVelocityView(x);

        auto r_dot_I = positionView(dx);
        auto v_dot_I = velocityView(dx);
        auto q_dot_BI = attitudeView(dx);
        auto omega_dot_B = angularVelocityView(dx);

        const Quat q_BI = normalized(q_BI_raw);

        // r_dot_I = v_I
        assign(v_I, r_dot_I);
        r_dot_I = v_I;

        // v_dot_I = R_BI(q) * F_B / m + a_I
        const Vec3 force_I = rotate(q_BI, input.force_B);

        const Vec3 acceleration_I =
            force_I / params_.mass
          + input.acceleration_I;

        assign(acceleration_I, v_dot_I);

        // q_dot_BI = 0.5 * q_BI ⊗ [0, omega_B]
        derivative_body_rates(q_BI, omega_B, q_dot_BI);

        // h_B = I_B * omega_B
        const Vec3 angularMomentum_B =
            params_.inertia_B * omega_B;

        // omega x h
        const Vec3 gyroscopicMoment_B =
            cross(omega_B, angularMomentum_B);

        // rhs = M - omega x h
        const Vec3 rotationalRhs_B =
            input.moment_B - gyroscopicMoment_B;

        // I_B * omega_dot_B = rhs
        solve3x3(
            params_.inertia_B,
            rotationalRhs_B,
            omega_dot_B
        );
    }

    void output(
        double t,
        const State& x,
        Output& output
    ) const noexcept {
        (void)t;

        assign(positionView(x), output.position_I);
        assign(velocityView(x), output.velocity_I);

        output.attitude_BI = normalized(attitudeView(x));

        assign(angularVelocityView(x), output.angularVelocity_B);
    }

    void normalizeState() noexcept {
        auto q_BI = attitudeView(state());
        normalizeQuaternionSafe(q_BI);
    }

private:
    static Vec3ConstView positionView(const State& x) noexcept {
        return Vec3ConstView{x.data() + RX};
    }

    static Vec3View positionView(State& x) noexcept {
        return Vec3View{x.data() + RX};
    }

    static Vec3ConstView velocityView(const State& x) noexcept {
        return Vec3ConstView{x.data() + VX};
    }

    static Vec3View velocityView(State& x) noexcept {
        return Vec3View{x.data() + VX};
    }

    static QuatConstView attitudeView(const State& x) noexcept {
        return QuatConstView{x.data() + QW};
    }

    static QuatView attitudeView(State& x) noexcept {
        return QuatView{x.data() + QW};
    }

    static Vec3ConstView angularVelocityView(const State& x) noexcept {
        return Vec3ConstView{x.data() + WX};
    }

    static Vec3View angularVelocityView(State& x) noexcept {
        return Vec3View{x.data() + WX};
    }

    void initializeState() noexcept {
        auto& x = state();

        x[RX] = 0.0;
        x[RY] = 0.0;
        x[RZ] = 0.0;

        x[VX] = 0.0;
        x[VY] = 0.0;
        x[VZ] = 0.0;

        x[QW] = 1.0;
        x[QX] = 0.0;
        x[QY] = 0.0;
        x[QZ] = 0.0;

        x[WX] = 0.0;
        x[WY] = 0.0;
        x[WZ] = 0.0;
    }

    static void normalizeQuaternionSafe(QuatView q) noexcept {
        const double n2 = squared_norm(q);

        if (n2 <= 0.0) {
            set_identity(q);
            return;
        }

        const double invNorm = 1.0 / std::sqrt(n2);

        q.w() *= invNorm;
        q.x() *= invNorm;
        q.y() *= invNorm;
        q.z() *= invNorm;
    }

    template <Vec3Readable B, Vec3Writable X>
        requires std::same_as<vec_value_t<B>, double> &&
                 std::same_as<vec_value_t<X>, double>
    static void solve3x3(
        const Mat3& a,
        const B& b,
        X& x
    ) noexcept {
        const double a00 = a(0, 0);
        const double a01 = a(0, 1);
        const double a02 = a(0, 2);

        const double a10 = a(1, 0);
        const double a11 = a(1, 1);
        const double a12 = a(1, 2);

        const double a20 = a(2, 0);
        const double a21 = a(2, 1);
        const double a22 = a(2, 2);

        const double c00 =  a11 * a22 - a12 * a21;
        const double c01 = -(a10 * a22 - a12 * a20);
        const double c02 =  a10 * a21 - a11 * a20;

        const double c10 = -(a01 * a22 - a02 * a21);
        const double c11 =  a00 * a22 - a02 * a20;
        const double c12 = -(a00 * a21 - a01 * a20);

        const double c20 =  a01 * a12 - a02 * a11;
        const double c21 = -(a00 * a12 - a02 * a10);
        const double c22 =  a00 * a11 - a01 * a10;

        const double det =
            a00 * c00 +
            a01 * c01 +
            a02 * c02;

        if (std::abs(det) <= 0.0) {
            set_zero(x);
            return;
        }

        const double invDet = 1.0 / det;

        // x = inv(A) * b = adj(A) / det * b
        //
        // adj(A) = transpose(cofactor(A))
        x.x() = invDet * (
            c00 * b.x() +
            c10 * b.y() +
            c20 * b.z()
        );

        x.y() = invDet * (
            c01 * b.x() +
            c11 * b.y() +
            c21 * b.z()
        );

        x.z() = invDet * (
            c02 * b.x() +
            c12 * b.y() +
            c22 * b.z()
        );
    }

private:
    Params params_{};
};

} // namespace simkit