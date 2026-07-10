#include "simkit/math/lyapunov.h"

namespace simkit {

static_assert(requires(
    const Mat<1, 1, double>& A,
    const Mat<1, 1, double>& B,
    const Mat<1, 1, double>& C,
    Mat<1, 1, double>& X
) {
    { sylvester_continuous(A, B, C, X) } -> std::same_as<bool>;
    { sylvester_continuous(A, B, C) } -> std::same_as<Mat<1, 1, double>>;
});

static_assert(requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 2, double>& Q,
    Mat<2, 2, double>& P
) {
    { lyapunov_continuous(A, Q, P) } -> std::same_as<bool>;
    { lyapunov_continuous(A, Q) } -> std::same_as<Mat<2, 2, double>>;

    { lyapunov_discrete(A, Q, P) } -> std::same_as<bool>;
    { lyapunov_discrete(A, Q) } -> std::same_as<Mat<2, 2, double>>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool sylvester_continuous_static_check() noexcept {
    const Mat<1, 1, T> A{T{2}};
    const Mat<1, 1, T> B{T{3}};
    const Mat<1, 1, T> C{T{10}};

    Mat<1, 1, T> X{};

    if (!sylvester_continuous(A, B, C, X)) {
        return false;
    }

    return scalar_near(X(0, 0), T{2}, T{1e-12});
}

template <typename T>
[[nodiscard]] constexpr bool lyapunov_continuous_static_check() noexcept {
    // A^T P + P A + Q = 0
    //
    // A = -2, Q = 8:
    //
    //     -2P -2P + 8 = 0
    //     P = 2

    const Mat<1, 1, T> A{T{-2}};
    const Mat<1, 1, T> Q{T{8}};

    Mat<1, 1, T> P{};

    if (!lyapunov_continuous(A, Q, P)) {
        return false;
    }

    return scalar_near(P(0, 0), T{2}, T{1e-12});
}

template <typename T>
[[nodiscard]] constexpr bool lyapunov_discrete_static_check() noexcept {
    // A^T P A - P + Q = 0
    //
    // A = 0.5, Q = 3:
    //
    //     0.25P - P + 3 = 0
    //     P = 4

    const Mat<1, 1, T> A{T{0.5}};
    const Mat<1, 1, T> Q{T{3}};

    Mat<1, 1, T> P{};

    if (!lyapunov_discrete(A, Q, P)) {
        return false;
    }

    return scalar_near(P(0, 0), T{4}, T{1e-12});
}

template <typename BadX>
concept AcceptsSylvesterScalarOutput = requires(
    const Mat<1, 1, double>& A,
    const Mat<1, 1, double>& B,
    const Mat<1, 1, double>& C,
    BadX& X
) {
    sylvester_continuous(A, B, C, X);
};

template <typename BadP>
concept AcceptsLyapunov2Output = requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 2, double>& Q,
    BadP& P
) {
    lyapunov_continuous(A, Q, P);
    lyapunov_discrete(A, Q, P);
};

} // namespace detail

static_assert(detail::sylvester_continuous_static_check<double>());
static_assert(detail::lyapunov_continuous_static_check<double>());
static_assert(detail::lyapunov_discrete_static_check<double>());

static_assert(detail::AcceptsSylvesterScalarOutput<Mat<1, 1, double>>);
static_assert(!detail::AcceptsSylvesterScalarOutput<Mat<2, 1, double>>);

static_assert(detail::AcceptsLyapunov2Output<Mat<2, 2, double>>);
static_assert(!detail::AcceptsLyapunov2Output<Mat<2, 1, double>>);

} // namespace simkit

int main() {
    return 0;
}