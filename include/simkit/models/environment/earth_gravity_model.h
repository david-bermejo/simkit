#pragma once

#include "simkit/core/model_base.h"
#include "simkit/math/vec.h"

#include <cstddef>
#include <cstdint>

namespace simkit {

// -----------------------------------------------------------------------------
// EarthGravityModel
//
// Algebraic Earth gravity model.
//
// Model:
//   - Central Newtonian gravity.
//   - Optional JGM-3 zonal harmonics up to J6.
//   - No tesseral/sectorial terms.
//   - Input position is assumed to be expressed in an Earth-centered inertial
//     frame whose Z axis is aligned with the Earth's rotation/polar axis.
//
// Notes:
//   - Zonal terms are axisymmetric, so no ECI/ECEF rotation is required.
//   - For full JGM-3 Cnm/Snm terms, a body-fixed Earth frame and Earth rotation
//     model would be required.
// -----------------------------------------------------------------------------

class EarthGravityModel
    : public AlgebraicModelBase<EarthGravityModel> {
public:
    enum class Degree : std::uint8_t {
        Central = 0,
        J2 = 2,
        J3 = 3,
        J4 = 4,
        J5 = 5,
        J6 = 6
    };

    struct Input {
        Vec3 position_I{};
    };

    struct Output {
        Vec3 acceleration_I{};
    };

    struct Config {
        Degree degree = Degree::Central;

        void validate() const;
    };

    EarthGravityModel();

    explicit EarthGravityModel(const Config& config);

    const Config& config() const noexcept;

    void setConfig(const Config& config);

    void evaluate(
        double t,
        const Input& input,
        Output& output
    ) const;

    Vec3 acceleration(
        const Vec3& position_I
    ) const;

private:
    Config config_{};
};

} // namespace simkit