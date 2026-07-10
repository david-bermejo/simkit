#include "simkit/math/eigen.h"

namespace simkit {

static_assert(requires(
    const Mat<2, 2, double>& A,
    Eigenvalues<2, double>& eigenvalues,
    double& radius
) {
    { eig(A, eigenvalues) } -> std::same_as<bool>;
    { eig(A) } -> std::same_as<Eigenvalues<2, double>>;

    { spectral_radius(A, radius) } -> std::same_as<bool>;
    { spectral_radius(A) } -> std::same_as<double>;
});

static_assert(requires(
    const Mat<2, 2, double>& S,
    Eigenvalues<2, double>& eigenvalues
) {
    { eigenvalues_from_real_schur(S, eigenvalues) } -> std::same_as<bool>;
    { eigenvalues_from_real_schur(S) } -> std::same_as<Eigenvalues<2, double>>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool eigenvalues_from_real_schur_diagonal_static_check() noexcept {
    const Mat<3, 3, T> S{
        T{-2}, T{0}, T{0},
        T{0},  T{3}, T{0},
        T{0},  T{0}, T{-1}
    };

    Eigenvalues<3, T> eigenvalues{};

    if (!eigenvalues_from_real_schur(S, eigenvalues)) {
        return false;
    }

    constexpr T tol = T{1e-12};

    return scalar_near(eigenvalues[0].real, T{-2}, tol) &&
           scalar_near(eigenvalues[0].imag, T{0}, tol) &&
           scalar_near(eigenvalues[1].real, T{3}, tol) &&
           scalar_near(eigenvalues[1].imag, T{0}, tol) &&
           scalar_near(eigenvalues[2].real, T{-1}, tol) &&
           scalar_near(eigenvalues[2].imag, T{0}, tol);
}

template <typename T>
[[nodiscard]] constexpr bool eigenvalues_from_real_schur_complex_block_static_check() noexcept {
    // Eigenvalues: -1 ± 2i.
    const Mat<2, 2, T> S{
        T{-1}, T{ 2},
        T{-2}, T{-1}
    };

    Eigenvalues<2, T> eigenvalues{};

    if (!eigenvalues_from_real_schur(S, eigenvalues)) {
        return false;
    }

    constexpr T tol = T{1e-12};

    return scalar_near(eigenvalues[0].real, T{-1}, tol) &&
           scalar_near(eigenvalues[1].real, T{-1}, tol) &&
           scalar_near(abs_value(eigenvalues[0].imag), T{2}, tol) &&
           scalar_near(abs_value(eigenvalues[1].imag), T{2}, tol) &&
           scalar_near(eigenvalues[0].imag, -eigenvalues[1].imag, tol);
}

template <typename T>
[[nodiscard]] constexpr bool spectral_radius_static_check() noexcept {
    Eigenvalues<3, T> eigenvalues{};

    eigenvalues[0] = ComplexValue<T>{T{-2}, T{0}};
    eigenvalues[1] = ComplexValue<T>{T{0}, T{3}};
    eigenvalues[2] = ComplexValue<T>{T{0.5}, T{0}};

    constexpr T tol = T{1e-12};

    return scalar_near(spectral_radius(eigenvalues), T{3}, tol);
}

} // namespace detail

static_assert(detail::eigenvalues_from_real_schur_diagonal_static_check<double>());
static_assert(detail::eigenvalues_from_real_schur_complex_block_static_check<double>());
static_assert(detail::spectral_radius_static_check<double>());

} // namespace simkit

int main() {
    return 0;
}