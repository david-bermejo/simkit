#include "simkit/control/stability.h"

namespace simkit::control {

namespace detail {
    static_assert(requires(
    const Mat<2, 2, double>& A,
    Eigenvalues<2, double>& eigenvalues,
    double& radius
) {
    { eig(A, eigenvalues) } -> std::same_as<bool>;
    { eig(A) } -> std::same_as<Eigenvalues<2, double>>;

    { spectral_radius(A, radius) } -> std::same_as<bool>;
    { spectral_radius(A) } -> std::same_as<double>;

    { is_hurwitz(A) } -> std::same_as<bool>;
    { is_schur_stable(A) } -> std::same_as<bool>;
});

template <typename T>
[[nodiscard]] constexpr bool stability_static_check() noexcept {
    Eigenvalues<2, T> continuous_stable{};
    continuous_stable[0] = ComplexValue<T>{T{-1}, T{ 2}};
    continuous_stable[1] = ComplexValue<T>{T{-1}, T{-2}};

    Eigenvalues<2, T> continuous_unstable{};
    continuous_unstable[0] = ComplexValue<T>{T{-1}, T{0}};
    continuous_unstable[1] = ComplexValue<T>{T{ 0}, T{0}};

    Eigenvalues<2, T> discrete_stable{};
    discrete_stable[0] = ComplexValue<T>{T{0.5}, T{ 0.2}};
    discrete_stable[1] = ComplexValue<T>{T{0.5}, T{-0.2}};

    Eigenvalues<2, T> discrete_unstable{};
    discrete_unstable[0] = ComplexValue<T>{T{1.0}, T{0}};
    discrete_unstable[1] = ComplexValue<T>{T{0.2}, T{0}};

    return is_hurwitz(continuous_stable) &&
          !is_hurwitz(continuous_unstable) &&
           is_schur_stable(discrete_stable) &&
          !is_schur_stable(discrete_unstable);
}

} // namespace detail

static_assert(detail::stability_static_check<double>());

} // namespace simkit::control

int main() {
    return 0;
}