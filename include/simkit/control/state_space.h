#pragma once

#include "simkit/math/mat.h"
#include "simkit/control/concepts.h"

#include <cstddef>
#include <concepts>

namespace simkit::control {

// -----------------------------------------------------------------------------
// State-space models
// -----------------------------------------------------------------------------

template <std::size_t States, std::size_t Inputs, std::size_t Outputs, typename T = double>
struct StateSpaceContinuous {
    using value_type = T;

    Mat<States, States, T> a{};
    Mat<States, Inputs, T> b{};
    Mat<Outputs, States, T> c{};
    Mat<Outputs, Inputs, T> d{};
};

template <std::size_t States, std::size_t Inputs, std::size_t Outputs, typename T = double>
struct StateSpaceDiscrete {
    using value_type = T;

    Mat<States, States, T> a{};
    Mat<States, Inputs, T> b{};
    Mat<Outputs, States, T> c{};
    Mat<Outputs, Inputs, T> d{};
    T dt{};
};

template <typename T>
concept StateSpaceScalar =
    std::floating_point<T>;

// -----------------------------------------------------------------------------
// State-space matrix concepts
// -----------------------------------------------------------------------------

template <typename AMat, typename BMat, typename CMat>
concept StateSpaceAbcMatrices =
    StateInputPair<AMat, BMat> &&
    StateOutputPair<AMat, CMat> &&
    std::floating_point<mat_value_t<AMat>>;

template <typename AMat, typename BMat, typename CMat, typename DMat>
concept StateSpaceAbcdMatrices =
    StateSpaceAbcMatrices<AMat, BMat, CMat> &&
    MatAnyReadable<DMat> &&
    SameMatScalar<AMat, DMat> &&
    (mat_rows_v<DMat> == mat_rows_v<CMat>) &&
    (mat_cols_v<DMat> == mat_cols_v<BMat>);

// -----------------------------------------------------------------------------
// Continuous factory: ss(...)
// -----------------------------------------------------------------------------

template <
    typename AMat,
    typename BMat,
    typename CMat,
    typename DMat
>
    requires StateSpaceAbcdMatrices<AMat, BMat, CMat, DMat>
[[nodiscard]] constexpr auto ss(
    const AMat& a,
    const BMat& b,
    const CMat& c,
    const DMat& d
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;
    constexpr std::size_t P = mat_rows_v<CMat>;

    StateSpaceContinuous<N, M, P, T> sys{};

    sys.a = a;
    sys.b = b;
    sys.c = c;
    sys.d = d;

    return sys;
}

template <
    typename AMat,
    typename BMat,
    typename CMat
>
    requires StateSpaceAbcMatrices<AMat, BMat, CMat>
[[nodiscard]] constexpr auto ss(
    const AMat& a,
    const BMat& b,
    const CMat& c
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t M = mat_cols_v<BMat>;
    constexpr std::size_t P = mat_rows_v<CMat>;

    Mat<P, M, T> d{};
    return ss(a, b, c, d);
}

// Explicit alias for readability.
template <
    typename AMat,
    typename BMat,
    typename CMat,
    typename DMat
>
    requires StateSpaceAbcdMatrices<AMat, BMat, CMat, DMat>
[[nodiscard]] constexpr auto ss_continuous(
    const AMat& a,
    const BMat& b,
    const CMat& c,
    const DMat& d
) noexcept {
    return ss(a, b, c, d);
}

template <
    typename AMat,
    typename BMat,
    typename CMat
>
    requires StateSpaceAbcMatrices<AMat, BMat, CMat>
[[nodiscard]] constexpr auto ss_continuous(
    const AMat& a,
    const BMat& b,
    const CMat& c
) noexcept {
    return ss(a, b, c);
}

// -----------------------------------------------------------------------------
// Discrete factory: ssd(...)
// -----------------------------------------------------------------------------

template <
    typename AMat,
    typename BMat,
    typename CMat,
    typename DMat,
    typename Dt
>
    requires StateSpaceAbcdMatrices<AMat, BMat, CMat, DMat> &&
             std::convertible_to<Dt, mat_value_t<AMat>>
[[nodiscard]] constexpr auto ssd(
    const AMat& a,
    const BMat& b,
    const CMat& c,
    const DMat& d,
    Dt dt
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;
    constexpr std::size_t P = mat_rows_v<CMat>;

    StateSpaceDiscrete<N, M, P, T> sys{};

    sys.a = a;
    sys.b = b;
    sys.c = c;
    sys.d = d;
    sys.dt = static_cast<T>(dt);

    return sys;
}

template <
    typename AMat,
    typename BMat,
    typename CMat,
    typename Dt
>
    requires StateSpaceAbcMatrices<AMat, BMat, CMat> &&
             std::convertible_to<Dt, mat_value_t<AMat>>
[[nodiscard]] constexpr auto ssd(
    const AMat& a,
    const BMat& b,
    const CMat& c,
    Dt dt
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t M = mat_cols_v<BMat>;
    constexpr std::size_t P = mat_rows_v<CMat>;

    Mat<P, M, T> d{};
    return ssd(a, b, c, d, dt);
}

// Explicit alias for readability.
template <
    typename AMat,
    typename BMat,
    typename CMat,
    typename DMat,
    typename Dt
>
    requires StateSpaceAbcdMatrices<AMat, BMat, CMat, DMat> &&
             std::convertible_to<Dt, mat_value_t<AMat>>
[[nodiscard]] constexpr auto ss_discrete(
    const AMat& a,
    const BMat& b,
    const CMat& c,
    const DMat& d,
    Dt dt
) noexcept {
    return ssd(a, b, c, d, dt);
}

template <
    typename AMat,
    typename BMat,
    typename CMat,
    typename Dt
>
    requires StateSpaceAbcMatrices<AMat, BMat, CMat> &&
             std::convertible_to<Dt, mat_value_t<AMat>>
[[nodiscard]] constexpr auto ss_discrete(
    const AMat& a,
    const BMat& b,
    const CMat& c,
    Dt dt
) noexcept {
    return ssd(a, b, c, dt);
}

} // namespace simkit::control