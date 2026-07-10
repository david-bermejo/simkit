#pragma once

#include "simkit/math/mat.h"
#include "simkit/math/schur.h"
#include "simkit/math/rank.h"
#include "simkit/control/controlability.h"
#include "simkit/control/observability.h"

#include <concepts>
#include <cstddef>

namespace simkit::control {

// -----------------------------------------------------------------------------
// Controllability / observability
// -----------------------------------------------------------------------------

template <MatAnyReadable AMat, MatAnyReadable BMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool is_controllable(
    const AMat& a,
    const BMat& b,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    constexpr std::size_t N = mat_rows_v<AMat>;

    if (!is_finite(a) || !is_finite(b)) {
        return false;
    }

    const auto controllability = controllability_matrix(a, b);
    return rank(controllability, tolerance) == N;
}

template <MatAnyReadable AMat, MatAnyReadable CMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_cols_v<CMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<CMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool is_observable(
    const AMat& a,
    const CMat& c_matrix,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    constexpr std::size_t N = mat_rows_v<AMat>;

    if (!is_finite(a) || !is_finite(c_matrix)) {
        return false;
    }

    const auto observability = observability_matrix(a, c_matrix);
    return rank(observability, tolerance) == N;
}

// -----------------------------------------------------------------------------
// PBH helpers
// -----------------------------------------------------------------------------
//
// Continuous-time stabilizability:
//     rank([lambda I - A, B]) = N for every lambda with Re(lambda) >= 0.
//
// Continuous-time detectability:
//     rank([lambda I - A; C]) = N for every lambda with Re(lambda) >= 0.
//
// Discrete-time variants replace Re(lambda) >= 0 with abs(lambda) >= 1.
//
// For complex Schur blocks alpha ± i beta, the complex PBH matrix is converted
// to a real equivalent:
//
//     rank_C(M) = N  <=>  rank_R([ Re(M) -Im(M)
//                                  Im(M)  Re(M) ]) = 2N
//

namespace detail {

template <MatAnyReadable AMat, MatAnyReadable BMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool pbh_stabilizable_real_rank_ok(
    const AMat& a,
    const BMat& b,
    mat_value_t<AMat> lambda,
    mat_value_t<AMat> tolerance
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;

    Mat<N, N + M, T> pbh{};

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            pbh(r, c) = (r == c ? lambda : T{}) - a(r, c);
        }

        for (std::size_t c = 0; c < M; ++c) {
            pbh(r, N + c) = b(r, c);
        }
    }

    return rank(pbh, tolerance) == N;
}

template <MatAnyReadable AMat, MatAnyReadable BMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool pbh_stabilizable_complex_rank_ok(
    const AMat& a,
    const BMat& b,
    mat_value_t<AMat> alpha,
    mat_value_t<AMat> beta,
    mat_value_t<AMat> tolerance
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t M = mat_cols_v<BMat>;
    constexpr std::size_t K = N + M;

    Mat<2 * N, 2 * K, T> realified{};

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            const T re = (r == c ? alpha : T{}) - a(r, c);
            const T im = (r == c ? beta : T{});

            realified(r, c) = re;
            realified(r, K + c) = -im;

            realified(N + r, c) = im;
            realified(N + r, K + c) = re;
        }

        for (std::size_t c = 0; c < M; ++c) {
            const T re = b(r, c);

            realified(r, N + c) = re;
            realified(r, K + N + c) = T{};

            realified(N + r, N + c) = T{};
            realified(N + r, K + N + c) = re;
        }
    }

    return rank(realified, tolerance) == 2 * N;
}

template <MatAnyReadable AMat, MatAnyReadable CMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_cols_v<CMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<CMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool pbh_detectable_real_rank_ok(
    const AMat& a,
    const CMat& c_matrix,
    mat_value_t<AMat> lambda,
    mat_value_t<AMat> tolerance
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t P = mat_rows_v<CMat>;

    Mat<N + P, N, T> pbh{};

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            pbh(r, c) = (r == c ? lambda : T{}) - a(r, c);
        }
    }

    for (std::size_t r = 0; r < P; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            pbh(N + r, c) = c_matrix(r, c);
        }
    }

    return rank(pbh, tolerance) == N;
}

template <MatAnyReadable AMat, MatAnyReadable CMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_cols_v<CMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<CMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool pbh_detectable_complex_rank_ok(
    const AMat& a,
    const CMat& c_matrix,
    mat_value_t<AMat> alpha,
    mat_value_t<AMat> beta,
    mat_value_t<AMat> tolerance
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;
    constexpr std::size_t P = mat_rows_v<CMat>;
    constexpr std::size_t Rows = N + P;

    Mat<2 * Rows, 2 * N, T> realified{};

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            const T re = (r == c ? alpha : T{}) - a(r, c);
            const T im = (r == c ? beta : T{});

            realified(r, c) = re;
            realified(r, N + c) = -im;

            realified(Rows + r, c) = im;
            realified(Rows + r, N + c) = re;
        }
    }

    for (std::size_t r = 0; r < P; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            const T re = c_matrix(r, c);

            realified(N + r, c) = re;
            realified(N + r, N + c) = T{};

            realified(Rows + N + r, c) = T{};
            realified(Rows + N + r, N + c) = re;
        }
    }

    return rank(realified, tolerance) == 2 * N;
}

template <typename T>
[[nodiscard]] constexpr T schur_block_scale_threshold(
    T scale,
    T tolerance
) noexcept {
    return tolerance * (scale > T{1} ? scale : T{1});
}

} // namespace detail

// -----------------------------------------------------------------------------
// Stabilizability
// -----------------------------------------------------------------------------

template <MatAnyReadable AMat, MatAnyReadable BMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool is_stabilizable_continuous(
    const AMat& a,
    const BMat& b,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    if (!is_finite(a) || !is_finite(b)) {
        return false;
    }

    Mat<N, N, T> z{};
    Mat<N, N, T> s{};

    if (!real_schur(a, z, s, std::size_t{}, tolerance)) {
        return false;
    }

    const T scale = simkit::detail::max_abs_entry(s);
    const T threshold = detail::schur_block_scale_threshold(scale, tolerance);

    for (std::size_t i = 0; i < N;) {
        const bool has_next = i + 1 < N;
        const bool is_block_2x2 = has_next && abs_value(s(i + 1, i)) > threshold;

        if (is_block_2x2) {
            const T alpha = T{0.5} * (s(i, i) + s(i + 1, i + 1));

            if (alpha >= -threshold) {
                const T det = s(i, i) * s(i + 1, i + 1) - s(i, i + 1) * s(i + 1, i);
                T beta2 = det - alpha * alpha;

                if (beta2 < T{}) {
                    beta2 = T{};
                }

                const T beta = sqrt_value(beta2);

                if (!detail::pbh_stabilizable_complex_rank_ok(a, b, alpha, beta, tolerance)) {
                    return false;
                }
            }

            i += 2;
        } else {
            const T lambda = s(i, i);

            if (lambda >= -threshold) {
                if (!detail::pbh_stabilizable_real_rank_ok(a, b, lambda, tolerance)) {
                    return false;
                }
            }

            ++i;
        }
    }

    return true;
}

template <MatAnyReadable AMat, MatAnyReadable BMat>
    requires requires(
        const AMat& a,
        const BMat& b,
        mat_value_t<AMat> tolerance
    ) {
        is_stabilizable_continuous(a, b, tolerance);
    }
[[nodiscard]] constexpr bool is_stabilizable(
    const AMat& a,
    const BMat& b,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    return is_stabilizable_continuous(a, b, tolerance);
}

template <MatAnyReadable AMat, MatAnyReadable BMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_rows_v<BMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<BMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool is_stabilizable_discrete(
    const AMat& a,
    const BMat& b,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    if (!is_finite(a) || !is_finite(b)) {
        return false;
    }

    Mat<N, N, T> z{};
    Mat<N, N, T> s{};

    if (!real_schur(a, z, s, std::size_t{}, tolerance)) {
        return false;
    }

    const T scale = simkit::detail::max_abs_entry(s);
    const T threshold = detail::schur_block_scale_threshold(scale, tolerance);
    const T radius_limit = T{1} - threshold;
    const T radius_limit2 = radius_limit > T{} ? radius_limit * radius_limit : T{};

    for (std::size_t i = 0; i < N;) {
        const bool has_next = i + 1 < N;
        const bool is_block_2x2 = has_next && abs_value(s(i + 1, i)) > threshold;

        if (is_block_2x2) {
            const T alpha = T{0.5} * (s(i, i) + s(i + 1, i + 1));
            const T det = s(i, i) * s(i + 1, i + 1) - s(i, i + 1) * s(i + 1, i);
            const T modulus2 = det;

            if (modulus2 >= radius_limit2) {
                T beta2 = det - alpha * alpha;

                if (beta2 < T{}) {
                    beta2 = T{};
                }

                const T beta = sqrt_value(beta2);

                if (!detail::pbh_stabilizable_complex_rank_ok(a, b, alpha, beta, tolerance)) {
                    return false;
                }
            }

            i += 2;
        } else {
            const T lambda = s(i, i);

            if (abs_value(lambda) >= radius_limit) {
                if (!detail::pbh_stabilizable_real_rank_ok(a, b, lambda, tolerance)) {
                    return false;
                }
            }

            ++i;
        }
    }

    return true;
}

// -----------------------------------------------------------------------------
// Detectability
// -----------------------------------------------------------------------------

template <MatAnyReadable AMat, MatAnyReadable CMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_cols_v<CMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<CMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool is_detectable_continuous(
    const AMat& a,
    const CMat& c_matrix,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    if (!is_finite(a) || !is_finite(c_matrix)) {
        return false;
    }

    Mat<N, N, T> z{};
    Mat<N, N, T> s{};

    if (!real_schur(a, z, s, std::size_t{}, tolerance)) {
        return false;
    }

    const T scale = simkit::detail::max_abs_entry(s);
    const T threshold = detail::schur_block_scale_threshold(scale, tolerance);

    for (std::size_t i = 0; i < N;) {
        const bool has_next = i + 1 < N;
        const bool is_block_2x2 = has_next && abs_value(s(i + 1, i)) > threshold;

        if (is_block_2x2) {
            const T alpha = T{0.5} * (s(i, i) + s(i + 1, i + 1));

            if (alpha >= -threshold) {
                const T det = s(i, i) * s(i + 1, i + 1) - s(i, i + 1) * s(i + 1, i);
                T beta2 = det - alpha * alpha;

                if (beta2 < T{}) {
                    beta2 = T{};
                }

                const T beta = sqrt_value(beta2);

                if (!detail::pbh_detectable_complex_rank_ok(a, c_matrix, alpha, beta, tolerance)) {
                    return false;
                }
            }

            i += 2;
        } else {
            const T lambda = s(i, i);

            if (lambda >= -threshold) {
                if (!detail::pbh_detectable_real_rank_ok(a, c_matrix, lambda, tolerance)) {
                    return false;
                }
            }

            ++i;
        }
    }

    return true;
}

template <MatAnyReadable AMat, MatAnyReadable CMat>
    requires requires(
        const AMat& a,
        const CMat& c,
        mat_value_t<AMat> tolerance
    ) {
        is_detectable_continuous(a, c, tolerance);
    }
[[nodiscard]] constexpr bool is_detectable(
    const AMat& a,
    const CMat& c_matrix,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    return is_detectable_continuous(a, c_matrix, tolerance);
}

template <MatAnyReadable AMat, MatAnyReadable CMat>
    requires (mat_rows_v<AMat> == mat_cols_v<AMat>) &&
             (mat_cols_v<CMat> == mat_rows_v<AMat>) &&
             std::same_as<mat_value_t<AMat>, mat_value_t<CMat>> &&
             std::floating_point<mat_value_t<AMat>>
[[nodiscard]] constexpr bool is_detectable_discrete(
    const AMat& a,
    const CMat& c_matrix,
    mat_value_t<AMat> tolerance = default_tolerance<mat_value_t<AMat>>() * mat_value_t<AMat>{100}
) noexcept {
    using T = mat_value_t<AMat>;

    constexpr std::size_t N = mat_rows_v<AMat>;

    if (!is_finite(a) || !is_finite(c_matrix)) {
        return false;
    }

    Mat<N, N, T> z{};
    Mat<N, N, T> s{};

    if (!real_schur(a, z, s, std::size_t{}, tolerance)) {
        return false;
    }

    const T scale = simkit::detail::max_abs_entry(s);
    const T threshold = detail::schur_block_scale_threshold(scale, tolerance);
    const T radius_limit = T{1} - threshold;
    const T radius_limit2 = radius_limit > T{} ? radius_limit * radius_limit : T{};

    for (std::size_t i = 0; i < N;) {
        const bool has_next = i + 1 < N;
        const bool is_block_2x2 = has_next && abs_value(s(i + 1, i)) > threshold;

        if (is_block_2x2) {
            const T alpha = T{0.5} * (s(i, i) + s(i + 1, i + 1));
            const T det = s(i, i) * s(i + 1, i + 1) - s(i, i + 1) * s(i + 1, i);
            const T modulus2 = det;

            if (modulus2 >= radius_limit2) {
                T beta2 = det - alpha * alpha;

                if (beta2 < T{}) {
                    beta2 = T{};
                }

                const T beta = sqrt_value(beta2);

                if (!detail::pbh_detectable_complex_rank_ok(a, c_matrix, alpha, beta, tolerance)) {
                    return false;
                }
            }

            i += 2;
        } else {
            const T lambda = s(i, i);

            if (abs_value(lambda) >= radius_limit) {
                if (!detail::pbh_detectable_real_rank_ok(a, c_matrix, lambda, tolerance)) {
                    return false;
                }
            }

            ++i;
        }
    }

    return true;
}

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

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