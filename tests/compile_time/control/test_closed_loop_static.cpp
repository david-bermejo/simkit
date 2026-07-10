#include "simkit/control/closed_loop.h"

namespace simkit::control {

static_assert(requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 1, double>& B,
    const Mat<1, 2, double>& K,
    Mat<2, 2, double>& Acl
) {
    { closed_loop_matrix(A, B, K, Acl) } -> std::same_as<void>;
    { closed_loop_matrix(A, B, K) } -> std::same_as<Mat<2, 2, double>>;

    { lqr_closed_loop(A, B, K, Acl) } -> std::same_as<void>;
    { lqr_closed_loop(A, B, K) } -> std::same_as<Mat<2, 2, double>>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool closed_loop_static_check() noexcept {
    const Mat<2, 2, T> A{
        T{0}, T{1},
        T{0}, T{0}
    };

    const Mat<2, 1, T> B{
        T{0},
        T{1}
    };

    const Mat<1, 2, T> K{
        T{2}, T{3}
    };

    const auto Acl = closed_loop_matrix(A, B, K);

    return Acl(0, 0) == T{0}  &&
           Acl(0, 1) == T{1}  &&
           Acl(1, 0) == T{-2} &&
           Acl(1, 1) == T{-3};
}

template <typename BadK>
concept AcceptsDoubleIntegratorFeedbackGain = requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 1, double>& B,
    const BadK& K
) {
    closed_loop_matrix(A, B, K);
};

} // namespace detail

static_assert(detail::closed_loop_static_check<double>());

static_assert(detail::AcceptsDoubleIntegratorFeedbackGain<Mat<1, 2, double>>);
static_assert(!detail::AcceptsDoubleIntegratorFeedbackGain<Mat<2, 1, double>>);

} // namespace simkit::

int main() {
    return 0;
}