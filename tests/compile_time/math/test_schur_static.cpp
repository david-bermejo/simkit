#include "simkit/math/schur.h"

namespace simkit {

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool scalar_near(T a, T b, T tolerance) noexcept {
    return abs_value(a - b) <= tolerance;
}

template <typename T>
[[nodiscard]] constexpr bool schur_diagonal_static_check() noexcept {
    const Mat<3, 3, T> A{
        T{1}, T{0}, T{0},
        T{0}, T{2}, T{0},
        T{0}, T{0}, T{3}
    };

    Mat<3, 3, T> Q{};
    Mat<3, 3, T> S{};

    if (!real_schur(A, Q, S)) {
        return false;
    }

    constexpr T tol = T{1e-10};

    return
        scalar_near(Q(0, 0), T{1}, tol) &&
        scalar_near(Q(1, 1), T{1}, tol) &&
        scalar_near(Q(2, 2), T{1}, tol) &&

        scalar_near(Q(0, 1), T{0}, tol) &&
        scalar_near(Q(0, 2), T{0}, tol) &&
        scalar_near(Q(1, 0), T{0}, tol) &&
        scalar_near(Q(1, 2), T{0}, tol) &&
        scalar_near(Q(2, 0), T{0}, tol) &&
        scalar_near(Q(2, 1), T{0}, tol) &&

        scalar_near(S(0, 0), T{1}, tol) &&
        scalar_near(S(1, 1), T{2}, tol) &&
        scalar_near(S(2, 2), T{3}, tol) &&

        scalar_near(S(1, 0), T{0}, tol) &&
        scalar_near(S(2, 0), T{0}, tol) &&
        scalar_near(S(2, 1), T{0}, tol);
}

template <typename T>
[[nodiscard]] constexpr bool schur_rotation_block_static_check() noexcept {
    // Already a valid real Schur 2x2 block.
    // Eigenvalues: -1 ± 2i, stable complex pair.
    const Mat<2, 2, T> A{
        T{-1}, T{ 2},
        T{-2}, T{-1}
    };

    Mat<2, 2, T> Q{};
    Mat<2, 2, T> S{};

    if (!real_schur(A, Q, S)) {
        return false;
    }

    constexpr T tol = T{1e-10};

    // We mainly check reconstruction instead of exact Q/S,
    // because Schur form is not unique for 2x2 blocks.
    const auto QS = Q * S;
    const auto A_rec = QS * transposed(Q);

    return
        scalar_near(A_rec(0, 0), A(0, 0), tol) &&
        scalar_near(A_rec(0, 1), A(0, 1), tol) &&
        scalar_near(A_rec(1, 0), A(1, 0), tol) &&
        scalar_near(A_rec(1, 1), A(1, 1), tol);
}

} // namespace detail

static_assert(requires(
    const Mat<3, 3, double>& A,
    Mat<3, 3, double>& Q,
    Mat<3, 3, double>& S
) {
    { real_schur(A, Q, S) } -> std::same_as<bool>;
});

static_assert(detail::schur_diagonal_static_check<double>());
static_assert(detail::schur_rotation_block_static_check<double>());

} // namespace simkit

int main() {
    return 0;
}