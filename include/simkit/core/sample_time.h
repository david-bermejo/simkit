#pragma once

namespace simkit {

// -----------------------------------------------------------------------------
// SampleTime
// -----------------------------------------------------------------------------

enum class SampleMode {
    Inherited,   // Uses parent/system sample time
    Continuous,  // Continuous-time model, integrated by solver
    Fixed,       // Fixed sample period
    Manual       // Only stepped explicitly by parent/system
};

struct SampleTime {
    SampleMode mode = SampleMode::Inherited;
    double period = 0.0;

    static constexpr SampleTime inherited() noexcept {
        return SampleTime{SampleMode::Inherited, 0.0};
    }

    static constexpr SampleTime continuous() noexcept {
        return SampleTime{SampleMode::Continuous, 0.0};
    }

    static constexpr SampleTime fixed(double period_s) noexcept {
        return SampleTime{SampleMode::Fixed, period_s};
    }

    static constexpr SampleTime manual() noexcept {
        return SampleTime{SampleMode::Manual, 0.0};
    }

    constexpr bool isInherited() const noexcept {
        return mode == SampleMode::Inherited;
    }

    constexpr bool isContinuous() const noexcept {
        return mode == SampleMode::Continuous;
    }

    constexpr bool isFixed() const noexcept {
        return mode == SampleMode::Fixed;
    }

    constexpr bool isManual() const noexcept {
        return mode == SampleMode::Manual;
    }
};

} // namespace simkit