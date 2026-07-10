#include "simkit/control/analysis.h"

namespace simkit::control {

static_assert(requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 1, double>& B,
    const Mat<1, 2, double>& C
) {
    { is_controllable(A, B) } -> std::same_as<bool>;
    { is_observable(A, C) } -> std::same_as<bool>;

    { is_stabilizable(A, B) } -> std::same_as<bool>;
    { is_stabilizable_continuous(A, B) } -> std::same_as<bool>;
    { is_stabilizable_discrete(A, B) } -> std::same_as<bool>;

    { is_detectable(A, C) } -> std::same_as<bool>;
    { is_detectable_continuous(A, C) } -> std::same_as<bool>;
    { is_detectable_discrete(A, C) } -> std::same_as<bool>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool controllability_observability_static_check() noexcept {
    const Mat<2, 2, T> A{
        T{0}, T{1},
        T{0}, T{0}
    };

    const Mat<2, 1, T> B_good{
        T{0},
        T{1}
    };

    const Mat<2, 1, T> B_bad{
        T{1},
        T{0}
    };

    const Mat<1, 2, T> C_good{
        T{1}, T{0}
    };

    const Mat<1, 2, T> C_bad{
        T{0}, T{1}
    };

    return is_controllable(A, B_good) &&
          !is_controllable(A, B_bad) &&
           is_observable(A, C_good) &&
          !is_observable(A, C_bad);
}

template <typename T>
[[nodiscard]] constexpr bool stabilizable_detectable_static_check() noexcept {
    const Mat<2, 2, T> A{
        T{1},  T{0},
        T{0}, T{-2}
    };

    const Mat<2, 1, T> B_good{
        T{1},
        T{0}
    };

    const Mat<2, 1, T> B_bad{
        T{0},
        T{1}
    };

    const Mat<1, 2, T> C_good{
        T{1}, T{0}
    };

    const Mat<1, 2, T> C_bad{
        T{0}, T{1}
    };

    return is_stabilizable_continuous(A, B_good) &&
          !is_stabilizable_continuous(A, B_bad) &&
           is_detectable_continuous(A, C_good) &&
          !is_detectable_continuous(A, C_bad);
}

template <typename T>
[[nodiscard]] constexpr bool discrete_stabilizable_detectable_static_check() noexcept {
    const Mat<2, 2, T> A{
        T{1.2}, T{0},
        T{0},   T{0.5}
    };

    const Mat<2, 1, T> B_good{
        T{1},
        T{0}
    };

    const Mat<2, 1, T> B_bad{
        T{0},
        T{1}
    };

    const Mat<1, 2, T> C_good{
        T{1}, T{0}
    };

    const Mat<1, 2, T> C_bad{
        T{0}, T{1}
    };

    return is_stabilizable_discrete(A, B_good) &&
          !is_stabilizable_discrete(A, B_bad) &&
           is_detectable_discrete(A, C_good) &&
          !is_detectable_discrete(A, C_bad);
}

} // namespace detail

static_assert(detail::controllability_observability_static_check<double>());
static_assert(detail::stabilizable_detectable_static_check<double>());
static_assert(detail::discrete_stabilizable_detectable_static_check<double>());

} // namespace simkit::control

int main() {
    return 0;
}