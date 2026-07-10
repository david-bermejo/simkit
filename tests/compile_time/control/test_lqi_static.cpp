#include "simkit/control/lqi.h"

namespace simkit::control {

static_assert(requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 1, double>& B,
    const Mat<1, 2, double>& Ci,
    const Mat<3, 3, double>& Qaug,
    const Mat<1, 1, double>& R,
    Mat<1, 3, double>& K,
    Mat<3, 3, double>& P
) {
    { lqi_continuous(A, B, Ci, Qaug, R, K, P) } -> std::same_as<bool>;
    { lqi_continuous(A, B, Ci, Qaug, R) } -> std::same_as<LqiDecomposition<2, 1, 1, double>>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool lqi_augmented_system_static_check() noexcept {
    const Mat<2, 2, T> A{
        T{0}, T{1},
        T{0}, T{0}
    };

    const Mat<2, 1, T> B{
        T{0},
        T{1}
    };

    const Mat<1, 2, T> Ci{
        T{1}, T{0}
    };

    Mat<3, 3, T> Aaug{};
    Mat<3, 1, T> Baug{};

    build_lqi_continuous_augmented_system(A, B, Ci, Aaug, Baug);

    return Aaug(0, 0) == T{0}  &&
           Aaug(0, 1) == T{1}  &&
           Aaug(0, 2) == T{0}  &&

           Aaug(1, 0) == T{0}  &&
           Aaug(1, 1) == T{0}  &&
           Aaug(1, 2) == T{0}  &&

           Aaug(2, 0) == T{-1} &&
           Aaug(2, 1) == T{0}  &&
           Aaug(2, 2) == T{0}  &&

           Baug(0, 0) == T{0} &&
           Baug(1, 0) == T{1} &&
           Baug(2, 0) == T{0};
}

template <typename BadK>
concept AcceptsDoubleIntegratorLqiK = requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 1, double>& B,
    const Mat<1, 2, double>& Ci,
    const Mat<3, 3, double>& Qaug,
    const Mat<1, 1, double>& R,
    BadK& K,
    Mat<3, 3, double>& P
) {
    lqi_continuous(A, B, Ci, Qaug, R, K, P);
};

} // namespace detail

static_assert(detail::lqi_augmented_system_static_check<double>());

static_assert(detail::AcceptsDoubleIntegratorLqiK<Mat<1, 3, double>>);
static_assert(!detail::AcceptsDoubleIntegratorLqiK<Mat<1, 2, double>>);
static_assert(!detail::AcceptsDoubleIntegratorLqiK<Mat<3, 1, double>>);

} // namespace simkit::control

int main() {
    return 0;
}