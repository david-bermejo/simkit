#include "simkit/control/lqr.h"

namespace simkit::control {

static_assert(std::same_as<
    decltype(LqrDecomposition<3, 2, float>{}.k),
    Mat<2, 3, float>
>);

static_assert(std::same_as<
    decltype(LqrDecomposition<3, 2, float>{}.p),
    Mat<3, 3, float>
>);

static_assert(requires(
    const Mat<2, 2, double>& a,
    const Mat<2, 1, double>& b,
    const Mat<2, 2, double>& q,
    const Mat<1, 1, double>& r,
    Mat<1, 2, double>& k,
    Mat<2, 2, double>& p
) {
    { lqr_continuous(a, b, q, r, k, p) } -> std::same_as<bool>;
    { lqr(a, b, q, r, k, p) } -> std::same_as<bool>;
});

static_assert(requires(
    const Mat<2, 2, double>& a,
    const Mat<2, 1, double>& b,
    const Mat<2, 2, double>& q,
    const Mat<1, 1, double>& r
) {
    { lqr_continuous(a, b, q, r) } -> std::same_as<LqrDecomposition<2, 1, double>>;
    { lqr(a, b, q, r) } -> std::same_as<LqrDecomposition<2, 1, double>>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool lqr_continuous_double_integrator_static_check() noexcept {
    const Mat<2, 2, T> a{
        T{0}, T{1},
        T{0}, T{0}
    };

    const Mat<2, 1, T> b{
        T{0},
        T{1}
    };

    const Mat<2, 2, T> q{
        T{1}, T{0},
        T{0}, T{1}
    };

    const Mat<1, 1, T> r{
        T{1}
    };

    Mat<1, 2, T> k{};
    Mat<2, 2, T> p{};

    constexpr std::size_t max_schur_iterations = 256;
    constexpr T solver_tolerance = T{1e-12};

    if (!lqr_continuous(a, b, q, r, k, p, max_schur_iterations, solver_tolerance)) {
        return false;
    }

    constexpr T sqrt3 = T{1.7320508075688772935274463415058723669428};
    constexpr T check_tolerance = T{1e-7};

    return scalar_near(k(0, 0), T{1}, check_tolerance) &&
           scalar_near(k(0, 1), sqrt3, check_tolerance) &&

           scalar_near(p(0, 0), sqrt3, check_tolerance) &&
           scalar_near(p(0, 1), T{1}, check_tolerance) &&
           scalar_near(p(1, 0), T{1}, check_tolerance) &&
           scalar_near(p(1, 1), sqrt3, check_tolerance);
}

template <typename KMat>
concept AcceptsDoubleIntegratorLqrK = requires(
    const Mat<2, 2, double>& a,
    const Mat<2, 1, double>& b,
    const Mat<2, 2, double>& q,
    const Mat<1, 1, double>& r,
    KMat& k,
    Mat<2, 2, double>& p
) {
    lqr_continuous(a, b, q, r, k, p);
};

} // namespace detail

static_assert(detail::AcceptsDoubleIntegratorLqrK<Mat<1, 2, double>>);
static_assert(!detail::AcceptsDoubleIntegratorLqrK<Mat<2, 1, double>>);

static_assert(detail::lqr_continuous_double_integrator_static_check<double>());

} // namespace simkit::control

int main() {
    return 0;
}