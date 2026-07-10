#pragma once

#include <concepts>
#include <cstddef>
#include <type_traits>

#include "sample_time.h"
#include "simkit/numerics/solver_config.h"
#include "simkit/math/vec.h"

namespace simkit {

template <typename S>
concept StateVector =
    VecAnyReadable<S> &&
    VecAnyWritable<S> &&
    std::floating_point<vec_value_t<S>> &&
    (vec_size_v<S> > 0);

template <typename M>
concept HasIO = requires {
    typename M::Input;
    typename M::Output;
};

template <typename M>
concept HasSampleTime =
    requires(const M& model) {
        { model.sampleTime() } -> std::same_as<SampleTime>;
    };

template <typename M>
concept DynamicModel =
    HasIO<M> &&
    requires {
        typename M::State;
    } &&
    StateVector<typename M::State> &&
    requires(
        M& model,
        const M& cmodel,
        double t,
        const typename M::State& x,
        const typename M::Input& input,
        typename M::State& dx,
        typename M::Output& output
    ) {
        { model.state() } -> std::same_as<typename M::State&>;
        { cmodel.state() } -> std::same_as<const typename M::State&>;

        { cmodel.dynamics(t, x, input, dx) } -> std::same_as<void>;
        { cmodel.output(t, x, output) } -> std::same_as<void>;
    };

template <typename M>
concept DiscreteModel =
    HasIO<M> &&
    HasSampleTime<M> &&
    requires(
        M& model,
        double t,
        double dt,
        const typename M::Input& input,
        typename M::Output& output
    ) {
        { model.update(t, dt, input, output) } -> std::same_as<void>;
    };

template <typename M>
concept AlgebraicModel =
    HasIO<M> &&
    HasSampleTime<M> &&
    requires(
        M& model,
        double t,
        const typename M::Input& input,
        typename M::Output& output
    ) {
        { model.evaluate(t, input, output) } -> std::same_as<void>;
    };

template <typename M>
concept Subsystem =
    HasIO<M> &&
    HasSampleTime<M> &&
    requires(
        M& model,
        double t,
        double dt,
        const typename M::Input& input,
        typename M::Output& output,
        const SolverConfig& solverConfig
    ) {
        { model.step(t, dt, input, output, solverConfig) } -> std::same_as<void>;
    };

template <typename M>
inline constexpr int model_concept_count =
    static_cast<int>(DynamicModel<M>) +
    static_cast<int>(DiscreteModel<M>) +
    static_cast<int>(AlgebraicModel<M>) +
    static_cast<int>(Subsystem<M>);

template <typename M>
concept Model =
    model_concept_count<M> >= 1;

template <typename M>
concept UnambiguousModel =
    model_concept_count<M> == 1;

} // namespace simkit