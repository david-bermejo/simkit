#pragma once

#include "simkit/core/model_concepts.h"
#include "simkit/core/sample_time.h"
#include "simkit/math/vec.h"
#include "simkit/numerics/solver_config.h"

#include <array>
#include <cstddef>

namespace simkit {

// -----------------------------------------------------------------------------
// Model category tags
// -----------------------------------------------------------------------------

struct AlgebraicModelTag {};
struct DynamicModelTag {};
struct DiscreteModelTag {};
struct SubsystemTag {};

// -----------------------------------------------------------------------------
// Deferred CRTP checks
// -----------------------------------------------------------------------------

namespace detail {

template <typename Derived>
consteval void require_dynamic_model() {
    static_assert(
        DynamicModel<Derived>,
        "DynamicModelBase<Derived, N> requires Derived to satisfy simkit::DynamicModel."
    );

    static_assert(
        UnambiguousModel<Derived>,
        "DynamicModelBase<Derived, N> requires Derived to satisfy exactly one SimKit model concept."
    );
}

template <typename Derived>
consteval void require_algebraic_model() {
    static_assert(
        AlgebraicModel<Derived>,
        "AlgebraicModelBase<Derived> requires Derived to satisfy simkit::AlgebraicModel."
    );

    static_assert(
        UnambiguousModel<Derived>,
        "AlgebraicModelBase<Derived> requires Derived to satisfy exactly one SimKit model concept."
    );
}

template <typename Derived>
consteval void require_discrete_model() {
    static_assert(
        DiscreteModel<Derived>,
        "DiscreteModelBase<Derived> requires Derived to satisfy simkit::DiscreteModel."
    );

    static_assert(
        UnambiguousModel<Derived>,
        "DiscreteModelBase<Derived> requires Derived to satisfy exactly one SimKit model concept."
    );
}

template <typename Derived>
consteval void require_subsystem() {
    static_assert(
        Subsystem<Derived>,
        "SubsystemBase<Derived> requires Derived to satisfy simkit::Subsystem."
    );

    static_assert(
        UnambiguousModel<Derived>,
        "SubsystemBase<Derived> requires Derived to satisfy exactly one SimKit model concept."
    );
}

} // namespace detail

// -----------------------------------------------------------------------------
// ModelBase<Derived, Tag>
// -----------------------------------------------------------------------------

template <typename Derived, typename Tag>
class ModelBase {
public:
    using model_tag = Tag;

protected:
    constexpr Derived& derived() noexcept {
        return static_cast<Derived&>(*this);
    }

    constexpr const Derived& derived() const noexcept {
        return static_cast<const Derived&>(*this);
    }

    ModelBase() = default;
};

// -----------------------------------------------------------------------------
// DynamicModelBase<Derived, N, T>
// -----------------------------------------------------------------------------

template <typename Derived, std::size_t N, typename T = double>
    requires (N > 0)
class DynamicModelBase :
    public ModelBase<Derived, DynamicModelTag> {
public:
    using State = Vec<N, T>;

    State& state() noexcept {
        return state_;
    }

    const State& state() const noexcept {
        return state_;
    }

    SolverConfig& solverConfig() noexcept {
        return solver_config_;
    }

    const SolverConfig& solverConfig() const noexcept {
        return solver_config_;
    }

    void setSolverConfig(const SolverConfig& config) noexcept {
        solver_config_ = config;
    }

protected:
    DynamicModelBase() noexcept {
        detail::require_dynamic_model<Derived>();
    }

private:
    State state_{};
    SolverConfig solver_config_{};
};

// -----------------------------------------------------------------------------
// AlgebraicModelBase<Derived>
// -----------------------------------------------------------------------------

template <typename Derived>
class AlgebraicModelBase :
    public ModelBase<Derived, AlgebraicModelTag> {
public:
    SampleTime sampleTime() const noexcept {
        return sample_time_;
    }

    void setSampleTime(SampleTime sampleTime) noexcept {
        sample_time_ = sampleTime;
    }

protected:
    AlgebraicModelBase() noexcept {
        detail::require_algebraic_model<Derived>();
    }

    explicit AlgebraicModelBase(SampleTime sampleTime) noexcept
        : sample_time_(sampleTime)
    {
        detail::require_algebraic_model<Derived>();
    }

private:
    SampleTime sample_time_{SampleTime::inherited()};
};

// -----------------------------------------------------------------------------
// DiscreteModelBase<Derived>
// -----------------------------------------------------------------------------

template <typename Derived>
class DiscreteModelBase :
    public ModelBase<Derived, DiscreteModelTag> {
public:
    SampleTime sampleTime() const noexcept {
        return sample_time_;
    }

    void setSampleTime(SampleTime sampleTime) noexcept {
        sample_time_ = sampleTime;
    }

protected:
    DiscreteModelBase() noexcept {
        detail::require_discrete_model<Derived>();
    }

    explicit DiscreteModelBase(SampleTime sampleTime) noexcept
        : sample_time_(sampleTime)
    {
        detail::require_discrete_model<Derived>();
    }

private:
    SampleTime sample_time_{SampleTime::inherited()};
};

// -----------------------------------------------------------------------------
// SubsystemBase<Derived>
// -----------------------------------------------------------------------------

template <typename Derived>
class SubsystemBase :
    public ModelBase<Derived, SubsystemTag> {
public:
    SampleTime sampleTime() const noexcept {
        return sampleTime_;
    }

    void setSampleTime(SampleTime sampleTime) noexcept {
        sampleTime_ = sampleTime;
    }

protected:
    SubsystemBase() noexcept {
        detail::require_subsystem<Derived>();
    }

    explicit SubsystemBase(SampleTime sampleTime) noexcept
        : sampleTime_{sampleTime}
    {
        detail::require_subsystem<Derived>();
    }

private:
    SampleTime sampleTime_{SampleTime::inherited()};
};

} // namespace simkit