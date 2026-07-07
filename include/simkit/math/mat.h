#pragma once

#include "vec.h"

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace simkit {

struct MatTag {};

// -----------------------------------------------------------------------------
// Mat<Rows, Cols, T>: owning fixed-size row-major matrix
// -----------------------------------------------------------------------------

template <std::size_t Rows, std::size_t Cols, typename T = double>
class Mat {
    static_assert(Rows > 0, "Mat<Rows, Cols, T> requires Rows > 0.");
    static_assert(Cols > 0, "Mat<Rows, Cols, T> requires Cols > 0.");

public:
    using value_type = T;
    using mat_tag = MatTag;

    constexpr Mat() noexcept = default;

    template <typename... Args>
        requires (sizeof...(Args) == Rows * Cols && (std::convertible_to<Args, T> && ...))
    constexpr explicit Mat(Args... args) noexcept
        : data_{static_cast<T>(args)...}
    {}

    constexpr T& operator()(std::size_t row, std::size_t col) noexcept {
        return data_[row * Cols + col];
    }

    constexpr const T& operator()(std::size_t row, std::size_t col) const noexcept {
        return data_[row * Cols + col];
    }

    constexpr T& operator[](std::size_t i) noexcept {
        return data_[i];
    }

    constexpr const T& operator[](std::size_t i) const noexcept {
        return data_[i];
    }

    constexpr T* data() noexcept {
        return data_.data();
    }

    constexpr const T* data() const noexcept {
        return data_.data();
    }

    static constexpr std::size_t rows() noexcept {
        return Rows;
    }

    static constexpr std::size_t cols() noexcept {
        return Cols;
    }

    static constexpr std::size_t size() noexcept {
        return Rows * Cols;
    }

    constexpr void set_zero() noexcept {
        for (std::size_t i = 0; i < Rows * Cols; ++i) {
            data_[i] = T{};
        }
    }

    constexpr void set_identity() noexcept requires (Rows == Cols) {
        set_zero();

        for (std::size_t i = 0; i < Rows; ++i) {
            (*this)(i, i) = T{1};
        }
    }

    static constexpr Mat identity() noexcept requires (Rows == Cols) {
        Mat out{};
        out.set_identity();
        return out;
    }

    static constexpr Mat zero() noexcept {
        return Mat{};
    }

private:
    std::array<T, Rows * Cols> data_{};
};

// Common aliases

using Mat2 = Mat<2, 2>;
using Mat3 = Mat<3, 3>;
using Mat4 = Mat<4, 4>;

template <typename T>
using Mat2T = Mat<2, 2, T>;

template <typename T>
using Mat3T = Mat<3, 3, T>;

template <typename T>
using Mat4T = Mat<4, 4, T>;

// -----------------------------------------------------------------------------
// MatView<Rows, Cols, T>: mutable non-owning contiguous row-major matrix view
// -----------------------------------------------------------------------------

template <std::size_t Rows, std::size_t Cols, typename T = double>
class MatView {
    static_assert(Rows > 0, "MatView<Rows, Cols, T> requires Rows > 0.");
    static_assert(Cols > 0, "MatView<Rows, Cols, T> requires Cols > 0.");

public:
    using value_type = T;
    using mat_tag = MatTag;

    explicit constexpr MatView(T* data) noexcept
        : data_{data}
    {}

    explicit constexpr MatView(Mat<Rows, Cols, T>& mat) noexcept
        : data_{mat.data()}
    {}

    constexpr T& operator()(std::size_t row, std::size_t col) noexcept {
        return data_[row * Cols + col];
    }

    constexpr const T& operator()(std::size_t row, std::size_t col) const noexcept {
        return data_[row * Cols + col];
    }

    constexpr T& operator[](std::size_t i) noexcept {
        return data_[i];
    }

    constexpr const T& operator[](std::size_t i) const noexcept {
        return data_[i];
    }

    constexpr T* data() noexcept {
        return data_;
    }

    constexpr const T* data() const noexcept {
        return data_;
    }

    static constexpr std::size_t rows() noexcept {
        return Rows;
    }

    static constexpr std::size_t cols() noexcept {
        return Cols;
    }

    static constexpr std::size_t size() noexcept {
        return Rows * Cols;
    }

    constexpr void set_zero() noexcept {
        for (std::size_t i = 0; i < Rows * Cols; ++i) {
            data_[i] = T{};
        }
    }

    constexpr void set_identity() noexcept requires (Rows == Cols) {
        set_zero();

        for (std::size_t i = 0; i < Rows; ++i) {
            (*this)(i, i) = T{1};
        }
    }

private:
    T* data_;
};

using Mat2View = MatView<2, 2>;
using Mat3View = MatView<3, 3>;
using Mat4View = MatView<4, 4>;

template <typename T>
using Mat2ViewT = MatView<2, 2, T>;

template <typename T>
using Mat3ViewT = MatView<3, 3, T>;

template <typename T>
using Mat4ViewT = MatView<4, 4, T>;


// -----------------------------------------------------------------------------
// MatConstView<Rows, Cols, T>: immutable non-owning contiguous row-major matrix view
// -----------------------------------------------------------------------------

template <std::size_t Rows, std::size_t Cols, typename T = double>
class MatConstView {
    static_assert(Rows > 0, "MatConstView<Rows, Cols, T> requires Rows > 0.");
    static_assert(Cols > 0, "MatConstView<Rows, Cols, T> requires Cols > 0.");

public:
    using value_type = T;
    using mat_tag = MatTag;

    explicit constexpr MatConstView(const T* data) noexcept
        : data_{data}
    {}

    explicit constexpr MatConstView(const Mat<Rows, Cols, T>& mat) noexcept
        : data_{mat.data()}
    {}

    explicit constexpr MatConstView(const MatView<Rows, Cols, T>& mat) noexcept
        : data_{mat.data()}
    {}

    constexpr const T& operator()(std::size_t row, std::size_t col) const noexcept {
        return data_[row * Cols + col];
    }

    constexpr const T& operator[](std::size_t i) const noexcept {
        return data_[i];
    }

    constexpr const T* data() const noexcept {
        return data_;
    }

    static constexpr std::size_t rows() noexcept {
        return Rows;
    }

    static constexpr std::size_t cols() noexcept {
        return Cols;
    }

    static constexpr std::size_t size() noexcept {
        return Rows * Cols;
    }

private:
    const T* data_;
};

using Mat2ConstView = MatConstView<2, 2>;
using Mat3ConstView = MatConstView<3, 3>;
using Mat4ConstView = MatConstView<4, 4>;

template <typename T>
using Mat2ConstViewT = MatConstView<2, 2, T>;

template <typename T>
using Mat3ConstViewT = MatConstView<3, 3, T>;

template <typename T>
using Mat4ConstViewT = MatConstView<4, 4, T>;

// -----------------------------------------------------------------------------
// Mat concepts and traits
// -----------------------------------------------------------------------------

template <typename M>
concept HasMatTraits =
    requires {
        typename std::remove_cvref_t<M>::mat_tag;
        typename std::remove_cvref_t<M>::value_type;

        { std::remove_cvref_t<M>::rows() } -> std::same_as<std::size_t>;
        { std::remove_cvref_t<M>::cols() } -> std::same_as<std::size_t>;
        { std::remove_cvref_t<M>::size() } -> std::same_as<std::size_t>;
    } &&
    std::same_as<
        typename std::remove_cvref_t<M>::mat_tag,
        MatTag
    >;

template <typename M>
using mat_value_t = typename std::remove_cvref_t<M>::value_type;

template <typename M>
inline constexpr std::size_t mat_rows_v = std::remove_cvref_t<M>::rows();

template <typename M>
inline constexpr std::size_t mat_cols_v = std::remove_cvref_t<M>::cols();

template <typename M>
inline constexpr std::size_t mat_size_v = std::remove_cvref_t<M>::size();

template <typename M, std::size_t Rows, std::size_t Cols>
concept MatReadable =
    HasMatTraits<M> &&
    (mat_rows_v<M> == Rows) &&
    (mat_cols_v<M> == Cols) &&
    requires(const M& m, std::size_t r, std::size_t c, std::size_t i) {
        { m(r, c) } -> std::convertible_to<mat_value_t<M>>;
        { m[i] } -> std::convertible_to<mat_value_t<M>>;
    };

template <typename M, std::size_t Rows, std::size_t Cols>
concept MatWritable =
    MatReadable<M, Rows, Cols> &&
    requires(M& m, std::size_t r, std::size_t c, std::size_t i, mat_value_t<M> value) {
        { m(r, c) } -> std::same_as<mat_value_t<M>&>;
        { m[i] } -> std::same_as<mat_value_t<M>&>;

        m(r, c) = value;
        m[i] = value;
    };

template <typename M>
concept MatAnyReadable =
    HasMatTraits<M> &&
    MatReadable<M, mat_rows_v<M>, mat_cols_v<M>>;

template <typename M>
concept MatAnyWritable =
    HasMatTraits<M> &&
    MatWritable<M, mat_rows_v<M>, mat_cols_v<M>>;

template <typename A, typename B>
concept SameMatShape =
    HasMatTraits<A> &&
    HasMatTraits<B> &&
    (mat_rows_v<A> == mat_rows_v<B>) &&
    (mat_cols_v<A> == mat_cols_v<B>);

template <typename A, typename B>
concept SameMatScalar =
    HasMatTraits<A> &&
    HasMatTraits<B> &&
    std::same_as<mat_value_t<A>, mat_value_t<B>>;

template <typename S, typename M>
concept MatScalarCompatible =
    HasMatTraits<M> &&
    std::convertible_to<S, mat_value_t<M>>;

// -----------------------------------------------------------------------------
// Basic Mat operations
// -----------------------------------------------------------------------------

template <MatAnyWritable M>
constexpr void set_zero(M& m) noexcept {
    constexpr std::size_t Size = mat_size_v<M>;

    for (std::size_t i = 0; i < Size; ++i) {
        m[i] = mat_value_t<M>{};
    }
}

template <MatAnyWritable M>
    requires (mat_rows_v<M> == mat_cols_v<M>)
constexpr void set_identity(M& m) noexcept {
    using T = mat_value_t<M>;
    constexpr std::size_t N = mat_rows_v<M>;

    set_zero(m);

    for (std::size_t i = 0; i < N; ++i) {
        m(i, i) = T{1};
    }
}

template <MatAnyReadable Src, MatAnyWritable Dst>
    requires SameMatShape<Src, Dst> &&
             SameMatScalar<Src, Dst>
constexpr void assign(const Src& src, Dst& dst) noexcept {
    constexpr std::size_t Size = mat_size_v<Src>;

    for (std::size_t i = 0; i < Size; ++i) {
        dst[i] = src[i];
    }
}

template <MatAnyReadable A, MatAnyReadable B, MatAnyWritable Out>
    requires SameMatShape<A, B> &&
             SameMatShape<A, Out> &&
             SameMatScalar<A, B> &&
             SameMatScalar<A, Out>
constexpr void add(const A& a, const B& b, Out& out) noexcept {
    constexpr std::size_t Size = mat_size_v<A>;

    for (std::size_t i = 0; i < Size; ++i) {
        out[i] = a[i] + b[i];
    }
}

template <MatAnyReadable A, MatAnyReadable B, MatAnyWritable Out>
    requires SameMatShape<A, B> &&
             SameMatShape<A, Out> &&
             SameMatScalar<A, B> &&
             SameMatScalar<A, Out>
constexpr void subtract(const A& a, const B& b, Out& out) noexcept {
    constexpr std::size_t Size = mat_size_v<A>;

    for (std::size_t i = 0; i < Size; ++i) {
        out[i] = a[i] - b[i];
    }
}

template <MatAnyReadable A, MatAnyWritable Out, typename S>
    requires SameMatShape<A, Out> &&
             SameMatScalar<A, Out> &&
             MatScalarCompatible<S, A>
constexpr void scale(const A& a, S scalar, Out& out) noexcept {
    using T = mat_value_t<A>;
    constexpr std::size_t Size = mat_size_v<A>;

    const T s = static_cast<T>(scalar);

    for (std::size_t i = 0; i < Size; ++i) {
        out[i] = a[i] * s;
    }
}

template <MatAnyWritable M, typename S>
    requires MatScalarCompatible<S, M>
constexpr void scale_in_place(M& m, S scalar) noexcept {
    using T = mat_value_t<M>;
    constexpr std::size_t Size = mat_size_v<M>;

    const T s = static_cast<T>(scalar);

    for (std::size_t i = 0; i < Size; ++i) {
        m[i] *= s;
    }
}

template <MatAnyReadable A, MatAnyWritable Out>
    requires (mat_rows_v<Out> == mat_cols_v<A>) &&
             (mat_cols_v<Out> == mat_rows_v<A>) &&
             SameMatScalar<A, Out>
constexpr void transpose(const A& a, Out& out) noexcept {
    constexpr std::size_t Rows = mat_rows_v<A>;
    constexpr std::size_t Cols = mat_cols_v<A>;

    for (std::size_t r = 0; r < Rows; ++r) {
        for (std::size_t c = 0; c < Cols; ++c) {
            out(c, r) = a(r, c);
        }
    }
}

template <MatAnyReadable A>
[[nodiscard]] constexpr auto transpose(const A& a) noexcept {
    Mat<mat_cols_v<A>, mat_rows_v<A>, mat_value_t<A>> out{};
    transpose(a, out);
    return out;
}

// out = A * x
template <MatAnyReadable A, VecAnyReadable X, VecAnyWritable Out>
    requires (mat_cols_v<A> == vec_size_v<X>) &&
             (mat_rows_v<A> == vec_size_v<Out>) &&
             std::same_as<mat_value_t<A>, vec_value_t<X>> &&
             std::same_as<mat_value_t<A>, vec_value_t<Out>>
constexpr void multiply(const A& a, const X& x, Out& out) noexcept {
    using T = mat_value_t<A>;

    constexpr std::size_t Rows = mat_rows_v<A>;
    constexpr std::size_t Cols = mat_cols_v<A>;

    for (std::size_t r = 0; r < Rows; ++r) {
        T sum{};

        for (std::size_t c = 0; c < Cols; ++c) {
            sum += a(r, c) * x[c];
        }

        out[r] = sum;
    }
}

template <MatAnyReadable A, VecAnyReadable X>
    requires (mat_cols_v<A> == vec_size_v<X>) &&
             std::same_as<mat_value_t<A>, vec_value_t<X>>
[[nodiscard]] constexpr auto multiply(const A& a, const X& x) noexcept {
    Vec<mat_rows_v<A>, mat_value_t<A>> out{};
    multiply(a, x, out);
    return out;
}

// out = A * B
template <MatAnyReadable A, MatAnyReadable B, MatAnyWritable Out>
    requires (mat_cols_v<A> == mat_rows_v<B>) &&
             (mat_rows_v<Out> == mat_rows_v<A>) &&
             (mat_cols_v<Out> == mat_cols_v<B>) &&
             SameMatScalar<A, B> &&
             SameMatScalar<A, Out>
constexpr void multiply(const A& a, const B& b, Out& out) noexcept {
    using T = mat_value_t<A>;

    constexpr std::size_t Rows = mat_rows_v<A>;
    constexpr std::size_t Inner = mat_cols_v<A>;
    constexpr std::size_t Cols = mat_cols_v<B>;

    for (std::size_t r = 0; r < Rows; ++r) {
        for (std::size_t c = 0; c < Cols; ++c) {
            T sum{};

            for (std::size_t k = 0; k < Inner; ++k) {
                sum += a(r, k) * b(k, c);
            }

            out(r, c) = sum;
        }
    }
}

template <MatAnyReadable A, MatAnyReadable B>
    requires (mat_cols_v<A> == mat_rows_v<B>) &&
             SameMatScalar<A, B>
[[nodiscard]] constexpr auto multiply(const A& a, const B& b) noexcept {
    Mat<mat_rows_v<A>, mat_cols_v<B>, mat_value_t<A>> out{};
    multiply(a, b, out);
    return out;
}

// -----------------------------------------------------------------------------
// Mat operators
// -----------------------------------------------------------------------------

template <MatAnyReadable A, MatAnyReadable B>
    requires SameMatShape<A, B> &&
             SameMatScalar<A, B>
[[nodiscard]] constexpr auto operator+(const A& a, const B& b) noexcept {
    Mat<mat_rows_v<A>, mat_cols_v<A>, mat_value_t<A>> out{};
    add(a, b, out);
    return out;
}

template <MatAnyReadable A, MatAnyReadable B>
    requires SameMatShape<A, B> &&
             SameMatScalar<A, B>
[[nodiscard]] constexpr auto operator-(const A& a, const B& b) noexcept {
    Mat<mat_rows_v<A>, mat_cols_v<A>, mat_value_t<A>> out{};
    subtract(a, b, out);
    return out;
}

template <MatAnyReadable M>
[[nodiscard]] constexpr auto operator-(const M& m) noexcept {
    using T = mat_value_t<M>;

    Mat<mat_rows_v<M>, mat_cols_v<M>, T> out{};

    for (std::size_t i = 0; i < mat_size_v<M>; ++i) {
        out[i] = -m[i];
    }

    return out;
}

template <MatAnyReadable M, typename S>
    requires MatScalarCompatible<S, M>
[[nodiscard]] constexpr auto operator*(const M& m, S scalar) noexcept {
    Mat<mat_rows_v<M>, mat_cols_v<M>, mat_value_t<M>> out{};
    scale(m, scalar, out);
    return out;
}

template <typename S, MatAnyReadable M>
    requires MatScalarCompatible<S, M>
[[nodiscard]] constexpr auto operator*(S scalar, const M& m) noexcept {
    return m * scalar;
}

template <MatAnyReadable M, typename S>
    requires MatScalarCompatible<S, M>
[[nodiscard]] constexpr auto operator/(const M& m, S scalar) noexcept {
    using T = mat_value_t<M>;

    const T s = static_cast<T>(scalar);

    Mat<mat_rows_v<M>, mat_cols_v<M>, T> out{};

    for (std::size_t i = 0; i < mat_size_v<M>; ++i) {
        out[i] = m[i] / s;
    }

    return out;
}

template <MatAnyReadable A, VecAnyReadable X>
    requires (mat_cols_v<A> == vec_size_v<X>) &&
             std::same_as<mat_value_t<A>, vec_value_t<X>>
[[nodiscard]] constexpr auto operator*(const A& a, const X& x) noexcept {
    return multiply(a, x);
}

template <MatAnyReadable A, MatAnyReadable B>
    requires (mat_cols_v<A> == mat_rows_v<B>) &&
             SameMatScalar<A, B>
[[nodiscard]] constexpr auto operator*(const A& a, const B& b) noexcept {
    return multiply(a, b);
}

template <MatAnyWritable Lhs, MatAnyReadable Rhs>
    requires SameMatShape<Lhs, Rhs> &&
             SameMatScalar<Lhs, Rhs>
constexpr Lhs& operator+=(Lhs& lhs, const Rhs& rhs) noexcept {
    for (std::size_t i = 0; i < mat_size_v<Lhs>; ++i) {
        lhs[i] += rhs[i];
    }

    return lhs;
}

template <MatAnyWritable Lhs, MatAnyReadable Rhs>
    requires SameMatShape<Lhs, Rhs> &&
             SameMatScalar<Lhs, Rhs>
constexpr Lhs& operator-=(Lhs& lhs, const Rhs& rhs) noexcept {
    for (std::size_t i = 0; i < mat_size_v<Lhs>; ++i) {
        lhs[i] -= rhs[i];
    }

    return lhs;
}

template <MatAnyWritable M, typename S>
    requires MatScalarCompatible<S, M>
constexpr M& operator*=(M& m, S scalar) noexcept {
    scale_in_place(m, scalar);
    return m;
}

template <MatAnyWritable M, typename S>
    requires MatScalarCompatible<S, M>
constexpr M& operator/=(M& m, S scalar) noexcept {
    using T = mat_value_t<M>;

    const T s = static_cast<T>(scalar);

    for (std::size_t i = 0; i < mat_size_v<M>; ++i) {
        m[i] /= s;
    }

    return m;
}

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

static_assert(MatReadable<Mat3, 3, 3>);
static_assert(MatWritable<Mat3, 3, 3>);

static_assert(MatReadable<Mat3View, 3, 3>);
static_assert(MatWritable<Mat3View, 3, 3>);

static_assert(MatReadable<Mat3ConstView, 3, 3>);
static_assert(!MatWritable<Mat3ConstView, 3, 3>);

} // namespace simkit