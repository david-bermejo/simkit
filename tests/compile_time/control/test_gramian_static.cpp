#include "simkit/control/gramian.h"

namespace simkit::control {

static_assert(requires(
    const Mat<1, 1, double>& A,
    const Mat<1, 1, double>& B,
    const Mat<1, 1, double>& C,
    Mat<1, 1, double>& W
) {
    { controllability_gramian_continuous(A, B, W) } -> std::same_as<bool>;
    { controllability_gramian_continuous(A, B) } -> std::same_as<Mat<1, 1, double>>;

    { observability_gramian_continuous(A, C, W) } -> std::same_as<bool>;
    { observability_gramian_continuous(A, C) } -> std::same_as<Mat<1, 1, double>>;

    { controllability_gramian_discrete(A, B, W) } -> std::same_as<bool>;
    { controllability_gramian_discrete(A, B) } -> std::same_as<Mat<1, 1, double>>;

    { observability_gramian_discrete(A, C, W) } -> std::same_as<bool>;
    { observability_gramian_discrete(A, C) } -> std::same_as<Mat<1, 1, double>>;

    { controllability_gramian(A, B, W) } -> std::same_as<bool>;
    { controllability_gramian(A, B) } -> std::same_as<Mat<1, 1, double>>;

    { observability_gramian(A, C, W) } -> std::same_as<bool>;
    { observability_gramian(A, C) } -> std::same_as<Mat<1, 1, double>>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool continuous_gramian_static_check() noexcept {
    // A = -2, B = 3:
    //
    //     A W + W A^T + B B^T = 0
    //     -2W -2W + 9 = 0
    //     W = 9/4
    //
    // A = -2, C = 4:
    //
    //     A^T W + W A + C^T C = 0
    //     -2W -2W + 16 = 0
    //     W = 4

    const Mat<1, 1, T> A{T{-2}};
    const Mat<1, 1, T> B{T{3}};
    const Mat<1, 1, T> C{T{4}};

    Mat<1, 1, T> Wc{};
    Mat<1, 1, T> Wo{};

    if (!controllability_gramian_continuous(A, B, Wc)) {
        return false;
    }

    if (!observability_gramian_continuous(A, C, Wo)) {
        return false;
    }

    constexpr T tol = T{1e-12};

    return scalar_near(Wc(0, 0), T{2.25}, tol) &&
           scalar_near(Wo(0, 0), T{4}, tol);
}

template <typename T>
[[nodiscard]] constexpr bool discrete_gramian_static_check() noexcept {
    // A = 0.5, B = 3:
    //
    //     A W A^T - W + B B^T = 0
    //     0.25W - W + 9 = 0
    //     W = 12
    //
    // A = 0.5, C = 4:
    //
    //     A^T W A - W + C^T C = 0
    //     0.25W - W + 16 = 0
    //     W = 64/3

    const Mat<1, 1, T> A{T{0.5}};
    const Mat<1, 1, T> B{T{3}};
    const Mat<1, 1, T> C{T{4}};

    Mat<1, 1, T> Wc{};
    Mat<1, 1, T> Wo{};

    if (!controllability_gramian_discrete(A, B, Wc)) {
        return false;
    }

    if (!observability_gramian_discrete(A, C, Wo)) {
        return false;
    }

    constexpr T tol = T{1e-12};

    return scalar_near(Wc(0, 0), T{12}, tol) &&
           scalar_near(Wo(0, 0), T{64} / T{3}, tol);
}

template <typename BadW>
concept AcceptsScalarGramianOutput = requires(
    const Mat<1, 1, double>& A,
    const Mat<1, 1, double>& B,
    BadW& W
) {
    controllability_gramian_continuous(A, B, W);
    controllability_gramian_discrete(A, B, W);
};

} // namespace detail

static_assert(detail::continuous_gramian_static_check<double>());
static_assert(detail::discrete_gramian_static_check<double>());

static_assert(detail::AcceptsScalarGramianOutput<Mat<1, 1, double>>);
static_assert(!detail::AcceptsScalarGramianOutput<Mat<2, 1, double>>);

} // namespace simkit::control

int main() {
    return 0;
}