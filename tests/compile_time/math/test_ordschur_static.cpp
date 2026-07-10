#include "simkit/math/ordschur.h"

namespace simkit {

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool ordschur_stable_diagonal_static_check() noexcept {
    Mat<2, 2, T> Q{
        T{1}, T{0},
        T{0}, T{1}
    };

    Mat<2, 2, T> S{
        T{ 2}, T{0},
        T{ 0}, T{-1}
    };

    std::size_t stable_size{};

    if (!ordschur_stable(Q, S, stable_size)) {
        return false;
    }

    constexpr T tol = T{1e-10};

    return
        stable_size == 1 &&

        // Stable eigenvalue should now be first.
        S(0, 0) < T{} &&
        S(1, 1) > T{} &&

        scalar_near(S(0, 0), T{-1}, tol) &&
        scalar_near(S(1, 1), T{ 2}, tol) &&

        // Still quasi-upper-triangular.
        scalar_near(S(1, 0), T{0}, tol) &&

        // Q should remain finite/orthogonal enough for this trivial case.
        is_finite(Q) &&
        is_finite(S);
}

template <typename T>
[[nodiscard]] constexpr bool ordered_real_schur_stable_static_check() noexcept {
    const Mat<3, 3, T> A{
        T{ 3}, T{0}, T{0},
        T{ 0}, T{-2}, T{0},
        T{ 0}, T{0}, T{-1}
    };

    Mat<3, 3, T> Q{};
    Mat<3, 3, T> S{};
    std::size_t stable_size{};

    if (!ordered_real_schur_stable(A, Q, S, stable_size)) {
        return false;
    }

    constexpr T tol = T{1e-10};

    const auto QS = Q * S;
    const auto A_rec = QS * transposed(Q);

    return
        stable_size == 2 &&

        S(0, 0) < T{} &&
        S(1, 1) < T{} &&
        S(2, 2) > T{} &&

        scalar_near(A_rec(0, 0), A(0, 0), tol) &&
        scalar_near(A_rec(1, 1), A(1, 1), tol) &&
        scalar_near(A_rec(2, 2), A(2, 2), tol) &&

        is_finite(Q) &&
        is_finite(S);
}

} // namespace detail

static_assert(requires(
    Mat<2, 2, double>& Q,
    Mat<2, 2, double>& S,
    std::size_t& stable_size
) {
    { ordschur_stable(Q, S, stable_size) } -> std::same_as<bool>;
});

static_assert(requires(
    const Mat<3, 3, double>& A,
    Mat<3, 3, double>& Q,
    Mat<3, 3, double>& S,
    std::size_t& stable_size
) {
    { ordered_real_schur_stable(A, Q, S, stable_size) } -> std::same_as<bool>;
});

static_assert(detail::ordschur_stable_diagonal_static_check<double>());
static_assert(detail::ordered_real_schur_stable_static_check<double>());

} // namespace simkit

int main() {
    return 0;
}