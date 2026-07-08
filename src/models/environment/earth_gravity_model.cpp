#include "simkit/models/environment/earth_gravity_model.h"

#include "simkit/math/numeric.h"

#include <array>
#include <cmath>
#include <stdexcept>

namespace simkit {

namespace {

constexpr double earth_mu = 3.986004415e14;      // m^3/s^2
constexpr double earth_radius = 6378.1363e3;     // m

constexpr double earth_radius2 = earth_radius * earth_radius;
constexpr double earth_radius3 = earth_radius2 * earth_radius;
constexpr double earth_radius4 = earth_radius2 * earth_radius2;
constexpr double earth_radius5 = earth_radius4 * earth_radius;
constexpr double earth_radius6 = earth_radius3 * earth_radius3;

// JGM-3 zonal coefficients, conventional dimensionless Jn.
constexpr double jgm3_J2 =  0.1082635854e-2;
constexpr double jgm3_J3 = -0.2532435346e-5;
constexpr double jgm3_J4 = -0.1619331205e-5;
constexpr double jgm3_J5 = -0.2277161016e-6;
constexpr double jgm3_J6 =  0.5396484906e-6;

[[nodiscard]] constexpr std::size_t degreeToSize(
    EarthGravityModel::Degree degree
) noexcept {
    return static_cast<std::size_t>(degree);
}

[[nodiscard]] Vec3 centralAcceleration(
    const Vec3& position_I
) {
    const double r2 = squared_norm(position_I);
    const double r = std::sqrt(r2);

    if (!std::isfinite(r) || r <= default_tolerance<double>()) {
        throw std::runtime_error{
            "EarthGravityModel: position norm is too small or non-finite."
        };
    }

    return (-earth_mu / (r2 * r)) * position_I;
}

[[nodiscard]] Vec3 jgm3ZonalAcceleration(
    const Vec3& position_I,
    EarthGravityModel::Degree degree
) {
    const double x = position_I.x();
    const double y = position_I.y();
    const double z = position_I.z();

    const double r2 = x*x + y*y + z*z;

    if (!std::isfinite(r2) || r2 <= default_tolerance<double>()) {
        throw std::runtime_error{
            "EarthGravityModel: position norm is too small or non-finite."
        };
    }

    const double inv_r = 1.0 / std::sqrt(r2);
    const double inv_r2 = inv_r * inv_r;

    const double g3  = inv_r2 * inv_r;
    const double g5  = g3  * inv_r2;
    const double g7  = g5  * inv_r2;
    const double g9  = g7  * inv_r2;
    const double g11 = g9  * inv_r2;
    const double g13 = g11 * inv_r2;
    const double g15 = g13 * inv_r2;

    const double z2 = z * z;
    const double z3 = z2 * z;
    const double z4 = z2 * z2;
    const double z5 = z4 * z;
    const double z6 = z3 * z3;
    const double z7 = z6 * z;

    // Central gravity.
    Vec3 a{
        -earth_mu * x * g3,
        -earth_mu * y * g3,
        -earth_mu * z * g3
    };

    const auto max_degree =
        static_cast<std::uint8_t>(degree);

    if (max_degree < 2) {
        return a;
    }

    // J2
    {
        constexpr double c =
            -1.5 * jgm3_J2 * earth_mu * earth_radius2;

        a.x() += c * (x * g5 - 5.0 * x * z2 * g7);
        a.y() += c * (y * g5 - 5.0 * y * z2 * g7);
        a.z() += c * (3.0 * z * g5 - 5.0 * z3 * g7);
    }

    if (max_degree < 3) {
        return a;
    }

    // J3
    {
        constexpr double c =
            0.5 * jgm3_J3 * earth_mu * earth_radius3;

        a.x() += c * 5.0 * (
            7.0 * x * z3 * g9
          - 3.0 * x * z  * g7
        );

        a.y() += c * 5.0 * (
            7.0 * y * z3 * g9
          - 3.0 * y * z  * g7
        );

        a.z() += c * (
            3.0  * g5
          - 30.0 * z2 * g7
          + 35.0 * z4 * g9
        );
    }

    if (max_degree < 4) {
        return a;
    }

    // J4
    {
        constexpr double c =
            0.625 * jgm3_J4 * earth_mu * earth_radius4; // 5/8

        a.x() += c * (
            3.0  * x * g7
          - 42.0 * x * z2 * g9
          + 63.0 * x * z4 * g11
        );

        a.y() += c * (
            3.0  * y * g7
          - 42.0 * y * z2 * g9
          + 63.0 * y * z4 * g11
        );

        a.z() += c * (
            15.0 * z  * g7
          - 70.0 * z3 * g9
          + 63.0 * z5 * g11
        );
    }

    if (max_degree < 5) {
        return a;
    }

    // J5
    {
        constexpr double c =
            0.125 * jgm3_J5 * earth_mu * earth_radius5; // 1/8

        a.x() += c * 3.0 * (
            35.0  * x * z  * g9
          - 210.0 * x * z3 * g11
          + 231.0 * x * z5 * g13
        );

        a.y() += c * 3.0 * (
            35.0  * y * z  * g9
          - 210.0 * y * z3 * g11
          + 231.0 * y * z5 * g13
        );

        a.z() += c * (
            693.0 * z6 * g13
          - 945.0 * z4 * g11
          + 315.0 * z2 * g9
          - 15.0  * g7
        );
    }

    if (max_degree < 6) {
        return a;
    }

    // J6
    {
        constexpr double c =
            -0.0625 * jgm3_J6 * earth_mu * earth_radius6; // -1/16

        a.x() += c * (
            35.0   * x * g9
          - 945.0  * x * z2 * g11
          + 3465.0 * x * z4 * g13
          - 3003.0 * x * z6 * g15
        );

        a.y() += c * (
            35.0   * y * g9
          - 945.0  * y * z2 * g11
          + 3465.0 * y * z4 * g13
          - 3003.0 * y * z6 * g15
        );

        a.z() += c * (
            245.0  * z  * g9
          - 2205.0 * z3 * g11
          + 4851.0 * z5 * g13
          - 3003.0 * z7 * g15
        );
    }

    return a;
}

} // namespace

// -----------------------------------------------------------------------------
// Config
// -----------------------------------------------------------------------------

void EarthGravityModel::Config::validate() const {
    switch (degree) {
    case Degree::Central:
    case Degree::J2:
    case Degree::J3:
    case Degree::J4:
    case Degree::J5:
    case Degree::J6:
        return;
    }

    throw std::runtime_error{
        "EarthGravityModel: unsupported gravity degree."
    };
}

// -----------------------------------------------------------------------------
// Construction / configuration
// -----------------------------------------------------------------------------

EarthGravityModel::EarthGravityModel() {
    setConfig(Config{});
}

EarthGravityModel::EarthGravityModel(
    const Config& config
) {
    setConfig(config);
}

const EarthGravityModel::Config& EarthGravityModel::config() const noexcept {
    return config_;
}

void EarthGravityModel::setConfig(
    const Config& config
) {
    config.validate();
    config_ = config;
}

// -----------------------------------------------------------------------------
// Evaluation
// -----------------------------------------------------------------------------

void EarthGravityModel::evaluate(
    double /* t */,
    const Input& input,
    Output& output
) const {
    output.acceleration_I = acceleration(input.position_I);
}

Vec3 EarthGravityModel::acceleration(
    const Vec3& position_I
) const {
    if (!is_finite(position_I)) {
        throw std::runtime_error{
            "EarthGravityModel: position contains non-finite values."
        };
    }

    if (config_.degree == Degree::Central) {
        return centralAcceleration(position_I);
    }

    return jgm3ZonalAcceleration(position_I, config_.degree);
}

} // namespace simkit