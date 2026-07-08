#pragma once

#include "simkit/math/vec.h"
#include "simkit/math/constants.h"

#include <cmath>
#include <stdexcept>

namespace simkit::astro {

[[nodiscard]] inline double circular_orbit_speed(
    double mu,
    double radius
) {
    if (!std::isfinite(mu) || mu <= 0.0) {
        throw std::runtime_error{
            "circular_orbit_speed(): mu must be positive and finite."
        };
    }

    if (!std::isfinite(radius) || radius <= 0.0) {
        throw std::runtime_error{
            "circular_orbit_speed(): radius must be positive and finite."
        };
    }

    return std::sqrt(mu / radius);
}

[[nodiscard]] inline double orbital_period_circular(
    double mu,
    double radius
) {
    if (!std::isfinite(mu) || mu <= 0.0) {
        throw std::runtime_error{
            "orbital_period_circular(): mu must be positive and finite."
        };
    }

    if (!std::isfinite(radius) || radius <= 0.0) {
        throw std::runtime_error{
            "orbital_period_circular(): radius must be positive and finite."
        };
    }

    return two_pi<double> * std::sqrt(radius * radius * radius / mu);
}

[[nodiscard]] inline double specific_orbital_energy(
    const Vec3& r,
    const Vec3& v,
    double mu
) {
    const double r_norm = norm(r);
    const double v2 = squared_norm(v);

    if (!std::isfinite(r_norm) || r_norm <= 0.0) {
        throw std::runtime_error{
            "specific_orbital_energy(): invalid position norm."
        };
    }

    return 0.5 * v2 - mu / r_norm;
}

[[nodiscard]] inline Vec3 specific_angular_momentum(
    const Vec3& r,
    const Vec3& v
) noexcept {
    return cross(r, v);
}

} // namespace simkit::astro