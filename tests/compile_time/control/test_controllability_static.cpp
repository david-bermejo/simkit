#include "simkit/control/controllability.h"

namespace simkit::control {

static_assert(requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 1, double>& B,
    Mat<2, 2, double>& Ctrb
) {
    { controllability_matrix(A, B, Ctrb) } -> std::same_as<void>;
    { ctrb(A, B, Ctrb) } -> std::same_as<void>;
});

static_assert(requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 1, double>& B
) {
    { controllability_matrix(A, B) } -> std::same_as<Mat<2, 2, double>>;
    { ctrb(A, B) } -> std::same_as<Mat<2, 2, double>>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool controllability_double_integrator_static_check() noexcept {
    const Mat<2, 2, T> A{
        T{0}, T{1},
        T{0}, T{0}
    };

    const Mat<2, 1, T> B{
        T{0},
        T{1}
    };

    const auto Ctrb = controllability_matrix(A, B);

    return Ctrb(0, 0) == T{0} &&
           Ctrb(1, 0) == T{1} &&
           Ctrb(0, 1) == T{1} &&
           Ctrb(1, 1) == T{0};
}

template <typename BadOut>
concept AcceptsDoubleIntegratorCtrbOut = requires(
    const Mat<2, 2, double>& A,
    const Mat<2, 1, double>& B,
    BadOut& out
) {
    controllability_matrix(A, B, out);
};

} // namespace detail

static_assert(detail::controllability_double_integrator_static_check<double>());

static_assert(detail::AcceptsDoubleIntegratorCtrbOut<Mat<2, 2, double>>);
static_assert(!detail::AcceptsDoubleIntegratorCtrbOut<Mat<2, 1, double>>);

} // namespace simkit::control

int main() {
    return 0;
}