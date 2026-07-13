#pragma once

#include "vec.h"
#include "numeric.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace simkit {

struct MatTag {};

namespace detail {

template <typename M, std::size_t Rows, std::size_t Cols, typename T>
concept MatAssignableFrom =
    requires(const M& m, std::size_t r, std::size_t c, std::size_t i) {
        typename std::remove_cvref_t<M>::mat_tag;
        typename std::remove_cvref_t<M>::value_type;

        { std::remove_cvref_t<M>::rows() } -> std::same_as<std::size_t>;
        { std::remove_cvref_t<M>::cols() } -> std::same_as<std::size_t>;
        { std::remove_cvref_t<M>::size() } -> std::same_as<std::size_t>;

        { m(r, c) } -> std::convertible_to<T>;
        { m[i] } -> std::convertible_to<T>;
    } &&
    std::same_as<
        typename std::remove_cvref_t<M>::mat_tag,
        MatTag
    > &&
    (std::remove_cvref_t<M>::rows() == Rows) &&
    (std::remove_cvref_t<M>::cols() == Cols) &&
    (std::remove_cvref_t<M>::size() == Rows * Cols) &&
    std::same_as<
        typename std::remove_cvref_t<M>::value_type,
        T
    >;

template <std::size_t Size, typename T, typename Src>
constexpr void copy_mat_values(const Src& src, T* dst) noexcept {
    for (std::size_t i = 0; i < Size; ++i) {
        dst[i] = src[i];
    }
}

} // namespace detail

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

    template <typename Rhs>
        requires detail::MatAssignableFrom<Rhs, Rows, Cols, T> &&
                (!std::same_as<std::remove_cvref_t<Rhs>, Mat>)
    constexpr explicit Mat(const Rhs& rhs) noexcept {
        detail::copy_mat_values<Rows * Cols, T>(rhs, data_.data());
    }

    constexpr Mat& operator=(const Mat& rhs) noexcept = default;

    template <typename Rhs>
        requires detail::MatAssignableFrom<Rhs, Rows, Cols, T> &&
                (!std::same_as<std::remove_cvref_t<Rhs>, Mat>)
    constexpr Mat& operator=(const Rhs& rhs) noexcept {
        detail::copy_mat_values<Rows * Cols, T>(rhs, data_.data());
        return *this;
    }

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

    constexpr T* begin() noexcept {
        return data_.data();
    }

    constexpr T* end() noexcept {
        return data_.data() + Rows * Cols;
    }

    constexpr const T* begin() const noexcept {
        return data_.data();
    }

    constexpr const T* end() const noexcept {
        return data_.data() + Rows * Cols;
    }

    constexpr const T* cbegin() const noexcept {
        return data_.data();
    }

    constexpr const T* cend() const noexcept {
        return data_.data() + Rows * Cols;
    }

    constexpr T& front() noexcept {
        return data_[0];
    }

    constexpr const T& front() const noexcept {
        return data_[0];
    }

    constexpr T& back() noexcept {
        return data_[Rows * Cols - 1];
    }

    constexpr const T& back() const noexcept {
        return data_[Rows * Cols - 1];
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

    static constexpr Mat filled(T value) noexcept {
        Mat out{};

        for (std::size_t i = 0; i < Rows * Cols; ++i) {
            out[i] = value;
        }

        return out;
    }

private:
    std::array<T, Rows * Cols> data_{};
};

// Common aliases

using Mat1 = Mat<1, 1>;
using Mat2 = Mat<2, 2>;
using Mat3 = Mat<3, 3>;
using Mat4 = Mat<4, 4>;

template <typename T>
using Mat1T = Mat<1, 1, T>;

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

    constexpr MatView& operator=(const MatView& rhs) noexcept {
        detail::copy_mat_values<Rows * Cols, T>(rhs, data_);
        return *this;
    }

    template <typename Rhs>
        requires detail::MatAssignableFrom<Rhs, Rows, Cols, T> &&
                (!std::same_as<std::remove_cvref_t<Rhs>, MatView>)
    constexpr MatView& operator=(const Rhs& rhs) noexcept {
        detail::copy_mat_values<Rows * Cols, T>(rhs, data_);
        return *this;
    }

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

    constexpr T* begin() noexcept {
        return data_;
    }

    constexpr T* end() noexcept {
        return data_ + Rows * Cols;
    }

    constexpr const T* begin() const noexcept {
        return data_;
    }

    constexpr const T* end() const noexcept {
        return data_ + Rows * Cols;
    }

    constexpr const T* cbegin() const noexcept {
        return data_;
    }

    constexpr const T* cend() const noexcept {
        return data_ + Rows * Cols;
    }

    constexpr T& front() noexcept {
        return data_[0];
    }

    constexpr const T& front() const noexcept {
        return data_[0];
    }

    constexpr T& back() noexcept {
        return data_[Rows * Cols - 1];
    }

    constexpr const T& back() const noexcept {
        return data_[Rows * Cols - 1];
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

using Mat1View = MatView<1, 1>;
using Mat2View = MatView<2, 2>;
using Mat3View = MatView<3, 3>;
using Mat4View = MatView<4, 4>;

template <typename T>
using Mat1ViewT = MatView<1, 1, T>;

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

    constexpr const T* begin() const noexcept {
        return data_;
    }

    constexpr const T* end() const noexcept {
        return data_ + Rows * Cols;
    }

    constexpr const T* cbegin() const noexcept {
        return data_;
    }

    constexpr const T* cend() const noexcept {
        return data_ + Rows * Cols;
    }

    constexpr const T& front() const noexcept {
        return data_[0];
    }

    constexpr const T& back() const noexcept {
        return data_[Rows * Cols - 1];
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

using Mat1ConstView = MatConstView<1, 1>;
using Mat2ConstView = MatConstView<2, 2>;
using Mat3ConstView = MatConstView<3, 3>;
using Mat4ConstView = MatConstView<4, 4>;

template <typename T>
using Mat1ConstViewT = MatConstView<1, 1, T>;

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
// Higher-level matrix concepts
// -----------------------------------------------------------------------------

template <typename M>
concept MatSquareReadable =
    MatAnyReadable<M> &&
    (mat_rows_v<M> == mat_cols_v<M>);

template <typename M>
concept MatSquareWritable =
    MatAnyWritable<M> &&
    (mat_rows_v<M> == mat_cols_v<M>);

template <typename A, typename B>
concept SameMatScalarAs =
    MatAnyReadable<A> &&
    MatAnyReadable<B> &&
    SameMatScalar<A, B>;

template <typename A, typename B>
concept MatMultipliable =
    MatAnyReadable<A> &&
    MatAnyReadable<B> &&
    SameMatScalar<A, B> &&
    (mat_cols_v<A> == mat_rows_v<B>);

template <typename A, typename B, typename Out>
concept MatProductWritable =
    MatMultipliable<A, B> &&
    MatAnyWritable<Out> &&
    SameMatScalar<A, Out> &&
    (mat_rows_v<Out> == mat_rows_v<A>) &&
    (mat_cols_v<Out> == mat_cols_v<B>);

template <typename A, typename B>
concept MatAddable =
    MatAnyReadable<A> &&
    MatAnyReadable<B> &&
    SameMatShape<A, B> &&
    SameMatScalar<A, B>;

template <typename A, typename B, typename Out>
concept MatSumWritable =
    MatAddable<A, B> &&
    MatAnyWritable<Out> &&
    SameMatShape<A, Out> &&
    SameMatScalar<A, Out>;

template <typename A, typename B, typename Out>
concept MatDifferenceWritable =
    MatSumWritable<A, B, Out>;

template <typename A, typename Out>
concept MatTransposeWritable =
    MatAnyReadable<A> &&
    MatAnyWritable<Out> &&
    SameMatScalar<A, Out> &&
    (mat_rows_v<Out> == mat_cols_v<A>) &&
    (mat_cols_v<Out> == mat_rows_v<A>);

// -----------------------------------------------------------------------------
// Mat helpers
// -----------------------------------------------------------------------------

namespace detail {

template <MatAnyReadable M>
    requires std::floating_point<mat_value_t<M>>
[[nodiscard]] constexpr mat_value_t<M> max_abs_entry(const M& m) noexcept {
    using T = mat_value_t<M>;
    constexpr std::size_t Size = mat_size_v<M>;

    T out{};

    for (std::size_t i = 0; i < Size; ++i) {
        const T value = abs_value(m[i]);

        if (value > out) {
            out = value;
        }
    }

    return out;
}

template <MatAnyWritable M>
constexpr void swap_rows(
    M& m,
    std::size_t row_a,
    std::size_t row_b
) noexcept {
    if (row_a == row_b) {
        return;
    }

    using T = mat_value_t<M>;
    constexpr std::size_t Cols = mat_cols_v<M>;

    for (std::size_t c = 0; c < Cols; ++c) {
        const T tmp = m(row_a, c);
        m(row_a, c) = m(row_b, c);
        m(row_b, c) = tmp;
    }
}

template <VecAnyWritable V>
constexpr void swap_entries(
    V& v,
    std::size_t a,
    std::size_t b
) noexcept {
    if (a == b) {
        return;
    }

    using T = vec_value_t<V>;

    const T tmp = v[a];
    v[a] = v[b];
    v[b] = tmp;
}

} // namespace detail

// -----------------------------------------------------------------------------
// Basic Mat operations
// -----------------------------------------------------------------------------

template <MatAnyReadable M>
    requires std::floating_point<mat_value_t<M>>
[[nodiscard]] constexpr bool is_finite(const M& m) noexcept {
    constexpr std::size_t Size = mat_size_v<M>;

    for (std::size_t i = 0; i < Size; ++i) {
        if (!detail::is_finite_scalar(m[i])) {
            return false;
        }
    }

    return true;
}

template <MatAnyReadable A, MatAnyReadable B>
    requires SameMatShape<A, B> &&
             SameMatScalar<A, B> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool is_approx(
    const A& a,
    const B& b,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;
    constexpr std::size_t Size = mat_size_v<A>;

    T error2{};

    for (std::size_t i = 0; i < Size; ++i) {
        const T d = a[i] - b[i];
        error2 += d * d;
    }

    return error2 <= tolerance * tolerance;
}

template <MatAnyWritable M>
constexpr void set_zero(M& m) noexcept {
    constexpr std::size_t Size = mat_size_v<M>;

    for (std::size_t i = 0; i < Size; ++i) {
        m[i] = mat_value_t<M>{};
    }
}

template <MatAnyWritable M, typename S>
    requires MatScalarCompatible<S, M>
constexpr void fill(M& m, S value) noexcept {
    using T = mat_value_t<M>;
    constexpr std::size_t Size = mat_size_v<M>;

    const T converted_value = static_cast<T>(value);

    for (std::size_t i = 0; i < Size; ++i) {
        m[i] = converted_value;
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
constexpr void scale(M& m, S scalar) noexcept {
    using T = mat_value_t<M>;
    constexpr std::size_t Size = mat_size_v<M>;

    const T s = static_cast<T>(scalar);

    for (std::size_t i = 0; i < Size; ++i) {
        m[i] *= s;
    }
}

template <MatAnyReadable M, typename S>
    requires MatScalarCompatible<S, M>
[[nodiscard]] constexpr auto scaled(
    const M& m,
    S scalar
) noexcept {
    Mat<mat_rows_v<M>, mat_cols_v<M>, mat_value_t<M>> out{};
    scale(m, scalar, out);
    return out;
}

template <MatAnyWritable M>
    requires (mat_rows_v<M> == mat_cols_v<M>)
constexpr void transpose(M& m) noexcept {
    using T = mat_value_t<M>;
    constexpr std::size_t N = mat_rows_v<M>;

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = r + 1; c < N; ++c) {
            const T tmp = m(r, c);
            m(r, c) = m(c, r);
            m(c, r) = tmp;
        }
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
[[nodiscard]] constexpr auto transposed(const A& a) noexcept {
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

template <MatAnyReadable M>
    requires (mat_rows_v<M> == mat_cols_v<M>)
[[nodiscard]] constexpr mat_value_t<M> trace(const M& m) noexcept {
    using T = mat_value_t<M>;
    constexpr std::size_t N = mat_rows_v<M>;

    T out{};

    for (std::size_t i = 0; i < N; ++i) {
        out += m(i, i);
    }

    return out;
}

template <MatAnyWritable M>
    requires (mat_rows_v<M> == mat_cols_v<M>) &&
             std::floating_point<mat_value_t<M>>
constexpr void symmetrize(M& m) noexcept {
    using T = mat_value_t<M>;

    constexpr std::size_t N = mat_rows_v<M>;

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = r + 1; c < N; ++c) {
            const T value = T{0.5} * (m(r, c) + m(c, r));
            m(r, c) = value;
            m(c, r) = value;
        }
    }
}

template <MatAnyReadable M, MatAnyWritable Out>
    requires (mat_rows_v<M> == mat_cols_v<M>) &&
             SameMatShape<M, Out> &&
             SameMatScalar<M, Out> &&
             std::floating_point<mat_value_t<M>>
constexpr void symmetrize(const M& m, Out& out) noexcept {
    using T = mat_value_t<M>;

    constexpr std::size_t N = mat_rows_v<M>;

    for (std::size_t i = 0; i < N; ++i) {
        out(i, i) = m(i, i);
    }

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = r + 1; c < N; ++c) {
            const T value = T{0.5} * (m(r, c) + m(c, r));
            out(r, c) = value;
            out(c, r) = value;
        }
    }
}

template <MatAnyReadable M>
    requires (mat_rows_v<M> == mat_cols_v<M>) &&
             std::floating_point<mat_value_t<M>>
[[nodiscard]] constexpr auto symmetrized(const M& m) noexcept {
    Mat<mat_rows_v<M>, mat_cols_v<M>, mat_value_t<M>> out{};
    symmetrize(m, out);
    return out;
}

template <MatAnyReadable M>
    requires (mat_rows_v<M> == mat_cols_v<M>) &&
             std::floating_point<mat_value_t<M>>
[[nodiscard]] constexpr bool is_symmetric(
    const M& m,
    mat_value_t<M> tolerance = default_tolerance<mat_value_t<M>>()
) noexcept {
    using T = mat_value_t<M>;
    constexpr std::size_t N = mat_rows_v<M>;

    if (!is_finite(m)) {
        return false;
    }

    const T scale = detail::max_abs_entry(m);
    const T threshold = tolerance * (scale > T{1} ? scale : T{1});

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = r + 1; c < N; ++c) {
            if (abs_value(m(r, c) - m(c, r)) > threshold) {
                return false;
            }
        }
    }

    return true;
}

// -----------------------------------------------------------------------------
// Cholesky decomposition
// -----------------------------------------------------------------------------
//
// Computes:
//
//     A = L L^T
//
// where A must be symmetric positive definite and L is lower triangular.
//
// The factorization fails when:
// - A contains NaN or infinity.
// - A is not symmetric within tolerance.
// - A is not numerically positive definite.
//
// Output L is zeroed on failure.
//

template <MatAnyReadable A, MatAnyWritable L>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             SameMatShape<A, L> &&
             SameMatScalar<A, L> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool cholesky_decompose(
    const A& a,
    L& l,
    mat_value_t<A> tolerance =
        default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;

    if (!is_finite(a) ||
        !detail::is_finite_scalar(tolerance) ||
        tolerance < T{}) {
        set_zero(l);
        return false;
    }

    const T scale = detail::max_abs_entry(a);

    if (scale <= T{}) {
        set_zero(l);
        return false;
    }

    // Relative threshold. Unlike max(scale, 1), this preserves scale
    // invariance for very small but otherwise valid SPD matrices.
    const T threshold = tolerance * scale;

    // Cholesky is defined for symmetric matrices. Check this here rather than
    // silently using only one triangular half.
    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = r + 1; c < N; ++c) {
            if (abs_value(a(r, c) - a(c, r)) > threshold) {
                set_zero(l);
                return false;
            }
        }
    }

    set_zero(l);

    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            T sum = a(i, j);

            for (std::size_t k = 0; k < j; ++k) {
                sum -= l(i, k) * l(j, k);
            }

            if (!detail::is_finite_scalar(sum)) {
                set_zero(l);
                return false;
            }

            if (i == j) {
                // This is the Cholesky pivot. It must be strictly positive.
                // The threshold also rejects numerically singular SPD systems.
                if (sum <= threshold) {
                    set_zero(l);
                    return false;
                }

                l(i, j) = sqrt_value(sum);

                if (!detail::is_finite_scalar(l(i, j))) {
                    set_zero(l);
                    return false;
                }
            } else {
                const T diagonal = l(j, j);

                if (diagonal <= T{} ||
                    !detail::is_finite_scalar(diagonal)) {
                    set_zero(l);
                    return false;
                }

                l(i, j) = sum / diagonal;
            }
        }
    }

    return is_finite(l);
}

template <MatAnyReadable A>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] inline auto cholesky_decompose(
    const A& a,
    mat_value_t<A> tolerance =
        default_tolerance<mat_value_t<A>>()
) {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;

    Mat<N, N, T> l{};

    if (!cholesky_decompose(a, l, tolerance)) {
        throw std::runtime_error{
            "cholesky_decompose() failed: matrix is not numerically SPD."
        };
    }

    return l;
}

// -----------------------------------------------------------------------------
// Cholesky triangular solves
// -----------------------------------------------------------------------------

namespace detail {

// Solves in place:
//
//     L L^T x = b
//
// The input/output vector x must initially contain b.
// Preconditions:
// - L is a valid lower-triangular Cholesky factor.
// - Every diagonal entry of L is positive.
//
template <MatAnyReadable L, VecAnyWritable X>
    requires (mat_rows_v<L> == mat_cols_v<L>) &&
             (vec_size_v<X> == mat_rows_v<L>) &&
             std::same_as<mat_value_t<L>, vec_value_t<X>>
constexpr void solve_cholesky_in_place(
    const L& l,
    X& x
) noexcept {
    using T = mat_value_t<L>;

    constexpr std::size_t N = mat_rows_v<L>;

    // Forward substitution:
    //
    //     L y = b
    //
    // x stores y after this loop.
    for (std::size_t i = 0; i < N; ++i) {
        T sum = x[i];

        for (std::size_t j = 0; j < i; ++j) {
            sum -= l(i, j) * x[j];
        }

        x[i] = sum / l(i, i);
    }

    // Backward substitution:
    //
    //     L^T x = y
    //
    for (std::size_t ii = N; ii-- > 0;) {
        T sum = x[ii];

        for (std::size_t j = ii + 1; j < N; ++j) {
            sum -= l(j, ii) * x[j];
        }

        x[ii] = sum / l(ii, ii);
    }
}

// Matrix RHS version:
//
//     L L^T X = B
//
// X initially contains B. All RHS columns reuse the same factorization.
template <MatAnyReadable L, MatAnyWritable X>
    requires (mat_rows_v<L> == mat_cols_v<L>) &&
             (mat_rows_v<X> == mat_rows_v<L>) &&
             SameMatScalar<L, X>
constexpr void solve_cholesky_in_place(
    const L& l,
    X& x
) noexcept {
    using T = mat_value_t<L>;

    constexpr std::size_t N = mat_rows_v<L>;
    constexpr std::size_t K = mat_cols_v<X>;

    // Forward substitution: L Y = B.
    for (std::size_t col = 0; col < K; ++col) {
        for (std::size_t i = 0; i < N; ++i) {
            T sum = x(i, col);

            for (std::size_t j = 0; j < i; ++j) {
                sum -= l(i, j) * x(j, col);
            }

            x(i, col) = sum / l(i, i);
        }
    }

    // Backward substitution: L^T X = Y.
    for (std::size_t col = 0; col < K; ++col) {
        for (std::size_t ii = N; ii-- > 0;) {
            T sum = x(ii, col);

            for (std::size_t j = ii + 1; j < N; ++j) {
                sum -= l(j, ii) * x(j, col);
            }

            x(ii, col) = sum / l(ii, ii);
        }
    }
}

} // namespace detail

// -----------------------------------------------------------------------------
// Solve using an existing Cholesky factor
// -----------------------------------------------------------------------------

template <MatAnyReadable L, VecAnyReadable B, VecAnyWritable X>
    requires (mat_rows_v<L> == mat_cols_v<L>) &&
             (vec_size_v<B> == mat_rows_v<L>) &&
             (vec_size_v<X> == mat_rows_v<L>) &&
             std::same_as<mat_value_t<L>, vec_value_t<B>> &&
             std::same_as<mat_value_t<L>, vec_value_t<X>> &&
             std::floating_point<mat_value_t<L>>
[[nodiscard]] constexpr bool solve_cholesky(
    const L& l,
    const B& b,
    X& x,
    mat_value_t<L> tolerance =
        default_tolerance<mat_value_t<L>>()
) noexcept {
    using T = mat_value_t<L>;

    constexpr std::size_t N = mat_rows_v<L>;

    if (!is_finite(l) ||
        !is_finite(b) ||
        !detail::is_finite_scalar(tolerance) ||
        tolerance < T{}) {
        set_zero(x);
        return false;
    }

    T diagonal_scale{};

    for (std::size_t i = 0; i < N; ++i) {
        const T value = abs_value(l(i, i));

        if (value > diagonal_scale) {
            diagonal_scale = value;
        }
    }

    if (diagonal_scale <= T{}) {
        set_zero(x);
        return false;
    }

    const T threshold = tolerance * diagonal_scale;

    for (std::size_t i = 0; i < N; ++i) {
        if (l(i, i) <= threshold) {
            set_zero(x);
            return false;
        }

        x[i] = b[i];
    }

    detail::solve_cholesky_in_place(l, x);

    if (!is_finite(x)) {
        set_zero(x);
        return false;
    }

    return true;
}

template <MatAnyReadable L, MatAnyReadable B, MatAnyWritable X>
    requires (mat_rows_v<L> == mat_cols_v<L>) &&
             (mat_rows_v<B> == mat_rows_v<L>) &&
             (mat_rows_v<X> == mat_rows_v<L>) &&
             (mat_cols_v<X> == mat_cols_v<B>) &&
             SameMatScalar<L, B> &&
             SameMatScalar<L, X> &&
             std::floating_point<mat_value_t<L>>
[[nodiscard]] constexpr bool solve_cholesky(
    const L& l,
    const B& b,
    X& x,
    mat_value_t<L> tolerance =
        default_tolerance<mat_value_t<L>>()
) noexcept {
    using T = mat_value_t<L>;

    constexpr std::size_t N = mat_rows_v<L>;

    if (!is_finite(l) ||
        !is_finite(b) ||
        !detail::is_finite_scalar(tolerance) ||
        tolerance < T{}) {
        set_zero(x);
        return false;
    }

    T diagonal_scale{};

    for (std::size_t i = 0; i < N; ++i) {
        const T value = abs_value(l(i, i));

        if (value > diagonal_scale) {
            diagonal_scale = value;
        }
    }

    if (diagonal_scale <= T{}) {
        set_zero(x);
        return false;
    }

    const T threshold = tolerance * diagonal_scale;

    for (std::size_t i = 0; i < N; ++i) {
        if (l(i, i) <= threshold) {
            set_zero(x);
            return false;
        }
    }

    assign(b, x);
    detail::solve_cholesky_in_place(l, x);

    if (!is_finite(x)) {
        set_zero(x);
        return false;
    }

    return true;
}

// -----------------------------------------------------------------------------
// SPD linear system solver
// -----------------------------------------------------------------------------
//
// Solves:
//
//     A X = B
//
// where A must be symmetric positive definite.
//
// The matrix is factorized once:
//
//     A = L L^T
//
// and the factor is reused for every RHS column.
//

template <MatAnyReadable A, VecAnyReadable B, VecAnyWritable X>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (vec_size_v<B> == mat_rows_v<A>) &&
             (vec_size_v<X> == mat_rows_v<A>) &&
             std::same_as<mat_value_t<A>, vec_value_t<B>> &&
             std::same_as<mat_value_t<A>, vec_value_t<X>> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool solve_spd(
    const A& a,
    const B& b,
    X& x,
    mat_value_t<A> tolerance =
        default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;

    if (!is_finite(b)) {
        set_zero(x);
        return false;
    }

    Mat<N, N, T> l{};

    if (!cholesky_decompose(a, l, tolerance)) {
        set_zero(x);
        return false;
    }

    for (std::size_t i = 0; i < N; ++i) {
        x[i] = b[i];
    }

    detail::solve_cholesky_in_place(l, x);

    if (!is_finite(x)) {
        set_zero(x);
        return false;
    }

    return true;
}

template <MatAnyReadable A, MatAnyReadable B, MatAnyWritable X>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (mat_rows_v<B> == mat_rows_v<A>) &&
             (mat_rows_v<X> == mat_rows_v<A>) &&
             (mat_cols_v<X> == mat_cols_v<B>) &&
             SameMatScalar<A, B> &&
             SameMatScalar<A, X> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool solve_spd(
    const A& a,
    const B& b,
    X& x,
    mat_value_t<A> tolerance =
        default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;

    if (!is_finite(b)) {
        set_zero(x);
        return false;
    }

    Mat<N, N, T> l{};

    if (!cholesky_decompose(a, l, tolerance)) {
        set_zero(x);
        return false;
    }

    assign(b, x);
    detail::solve_cholesky_in_place(l, x);

    if (!is_finite(x)) {
        set_zero(x);
        return false;
    }

    return true;
}

template <MatAnyReadable A, VecAnyReadable B>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (vec_size_v<B> == mat_rows_v<A>) &&
             std::same_as<mat_value_t<A>, vec_value_t<B>> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] inline auto solve_spd(
    const A& a,
    const B& b,
    mat_value_t<A> tolerance =
        default_tolerance<mat_value_t<A>>()
) {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;

    Vec<N, T> x{};

    if (!solve_spd(a, b, x, tolerance)) {
        throw std::runtime_error{
            "solve_spd() failed: matrix is not numerically SPD."
        };
    }

    return x;
}

template <MatAnyReadable A, MatAnyReadable B>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (mat_rows_v<B> == mat_rows_v<A>) &&
             SameMatScalar<A, B> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] inline auto solve_spd(
    const A& a,
    const B& b,
    mat_value_t<A> tolerance =
        default_tolerance<mat_value_t<A>>()
) {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;
    constexpr std::size_t K = mat_cols_v<B>;

    Mat<N, K, T> x{};

    if (!solve_spd(a, b, x, tolerance)) {
        throw std::runtime_error{
            "solve_spd() failed: matrix is not numerically SPD."
        };
    }

    return x;
}

template <MatAnyReadable M>
    requires (mat_rows_v<M> == mat_cols_v<M>) &&
             std::floating_point<mat_value_t<M>>
[[nodiscard]] constexpr bool is_symmetric_positive_definite(
    const M& m,
    mat_value_t<M> tolerance =
        default_tolerance<mat_value_t<M>>()
) noexcept {
    using T = mat_value_t<M>;

    constexpr std::size_t N = mat_rows_v<M>;

    Mat<N, N, T> l{};
    return cholesky_decompose(m, l, tolerance);
}

template <MatAnyReadable M>
    requires (mat_rows_v<M> == mat_cols_v<M>) &&
             std::floating_point<mat_value_t<M>>
[[nodiscard]] constexpr bool is_positive_definite(
    const M& m,
    mat_value_t<M> tolerance =
        default_tolerance<mat_value_t<M>>()
) noexcept {
    return is_symmetric_positive_definite(m, tolerance);
}

template <MatAnyReadable M>
    requires (mat_rows_v<M> == mat_cols_v<M>) &&
             std::floating_point<mat_value_t<M>>
[[nodiscard]] constexpr bool is_spd(
    const M& m,
    mat_value_t<M> tolerance =
        default_tolerance<mat_value_t<M>>()
) noexcept {
    return is_symmetric_positive_definite(m, tolerance);
}

// -----------------------------------------------------------------------------
// Determinant functions
// -----------------------------------------------------------------------------

template <MatAnyReadable A>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (mat_rows_v<A> == 1)
[[nodiscard]] constexpr mat_value_t<A> determinant(
    const A& a
) noexcept {
    return a(0, 0);
}

template <MatAnyReadable A>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (mat_rows_v<A> == 2)
[[nodiscard]] constexpr mat_value_t<A> determinant(
    const A& a
) noexcept {
    return a(0, 0) * a(1, 1)
         - a(0, 1) * a(1, 0);
}

template <MatAnyReadable A>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (mat_rows_v<A> == 3)
[[nodiscard]] constexpr mat_value_t<A> determinant(
    const A& a
) noexcept {
    return a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1))
         - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0))
         + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
}

template <MatAnyReadable A>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (mat_rows_v<A> >= 4) &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr mat_value_t<A> determinant(
    const A& a,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;
    constexpr std::size_t N = mat_rows_v<A>;

    Mat<N, N, T> lu{a};

    const T scale = detail::max_abs_entry(lu);

    if (scale <= T{}) {
        return T{};
    }

    T result{1};
    int sign = 1;

    for (std::size_t k = 0; k < N; ++k) {
        std::size_t pivot = k;
        T pivot_abs = abs_value(lu(k, k));

        for (std::size_t r = k + 1; r < N; ++r) {
            const T candidate_abs = abs_value(lu(r, k));

            if (candidate_abs > pivot_abs) {
                pivot = r;
                pivot_abs = candidate_abs;
            }
        }

        if (pivot_abs <= tolerance * scale) {
            return T{};
        }

        if (pivot != k) {
            detail::swap_rows(lu, pivot, k);
            sign = -sign;
        }

        const T pivot_value = lu(k, k);
        result *= pivot_value;

        for (std::size_t r = k + 1; r < N; ++r) {
            const T factor = lu(r, k) / pivot_value;
            lu(r, k) = T{};

            for (std::size_t c = k + 1; c < N; ++c) {
                lu(r, c) -= factor * lu(k, c);
            }
        }
    }

    return sign < 0 ? -result : result;
}

template <MatAnyReadable A>
    requires (mat_rows_v<A> == mat_cols_v<A>)
[[nodiscard]] constexpr mat_value_t<A> det(
    const A& a
) noexcept {
    return determinant(a);
}

// -----------------------------------------------------------------------------
// Linear system of equations solver
// -----------------------------------------------------------------------------

template <MatAnyReadable A, VecAnyReadable B, VecAnyWritable X>
    requires (mat_rows_v<A> == 1) &&
             (mat_cols_v<A> == 1) &&
             (vec_size_v<B> == 1) &&
             (vec_size_v<X> == 1) &&
             std::same_as<mat_value_t<A>, vec_value_t<B>> &&
             std::same_as<mat_value_t<A>, vec_value_t<X>> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool linsolve(
    const A& a,
    const B& b,
    X& x,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    const T pivot = abs_value(a(0, 0));

    if (pivot <= tolerance) {
        set_zero(x);
        return false;
    }

    x[0] = b[0] / a(0, 0);
    return true;
}

template <MatAnyReadable A, VecAnyReadable B, VecAnyWritable X>
    requires (mat_rows_v<A> == 2) &&
             (mat_cols_v<A> == 2) &&
             (vec_size_v<B> == 2) &&
             (vec_size_v<X> == 2) &&
             std::same_as<mat_value_t<A>, vec_value_t<B>> &&
             std::same_as<mat_value_t<A>, vec_value_t<X>> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool linsolve(
    const A& a,
    const B& b,
    X& x,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    const T d = determinant(a);
    const T scale = detail::max_abs_entry(a);

    if (scale <= T{}) {
        set_zero(x);
        return false;
    }

    const T det_scale = scale * scale;

    if (abs_value(d) <= tolerance * det_scale) {
        set_zero(x);
        return false;
    }

    const T inv_d = T{1} / d;

    x[0] = inv_d * ( b[0] * a(1, 1) - a(0, 1) * b[1]);
    x[1] = inv_d * ( a(0, 0) * b[1] - b[0] * a(1, 0));

    return true;
}

template <MatAnyReadable A, VecAnyReadable B, VecAnyWritable X>
    requires (mat_rows_v<A> == 3) &&
             (mat_cols_v<A> == 3) &&
             (vec_size_v<B> == 3) &&
             (vec_size_v<X> == 3) &&
             std::same_as<mat_value_t<A>, vec_value_t<B>> &&
             std::same_as<mat_value_t<A>, vec_value_t<X>> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool linsolve(
    const A& a,
    const B& b,
    X& x,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    const T a00 = a(0, 0);
    const T a01 = a(0, 1);
    const T a02 = a(0, 2);

    const T a10 = a(1, 0);
    const T a11 = a(1, 1);
    const T a12 = a(1, 2);

    const T a20 = a(2, 0);
    const T a21 = a(2, 1);
    const T a22 = a(2, 2);

    const T c00 =  a11 * a22 - a12 * a21;
    const T c01 = -(a10 * a22 - a12 * a20);
    const T c02 =  a10 * a21 - a11 * a20;

    const T c10 = -(a01 * a22 - a02 * a21);
    const T c11 =  a00 * a22 - a02 * a20;
    const T c12 = -(a00 * a21 - a01 * a20);

    const T c20 =  a01 * a12 - a02 * a11;
    const T c21 = -(a00 * a12 - a02 * a10);
    const T c22 =  a00 * a11 - a01 * a10;

    const T d = a00 * c00 + a01 * c01 + a02 * c02;

    const T scale = detail::max_abs_entry(a);

    if (scale <= T{}) {
        set_zero(x);
        return false;
    }

    const T det_scale = scale * scale * scale;

    if (abs_value(d) <= tolerance * det_scale) {
        set_zero(x);
        return false;
    }

    const T inv_d = T{1} / d;

    x[0] = inv_d * (c00 * b[0] + c10 * b[1] + c20 * b[2]);
    x[1] = inv_d * (c01 * b[0] + c11 * b[1] + c21 * b[2]);
    x[2] = inv_d * (c02 * b[0] + c12 * b[1] + c22 * b[2]);

    return true;
}

template <MatAnyReadable A, VecAnyReadable B, VecAnyWritable X>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (mat_rows_v<A> >= 4) &&
             (vec_size_v<B> == mat_rows_v<A>) &&
             (vec_size_v<X> == mat_rows_v<A>) &&
             std::same_as<mat_value_t<A>, vec_value_t<B>> &&
             std::same_as<mat_value_t<A>, vec_value_t<X>> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool linsolve(
    const A& a,
    const B& b,
    X& x,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;

    Mat<N, N, T> lu{a};
    Vec<N, T> rhs{b};

    const T scale = detail::max_abs_entry(lu);

    if (scale <= T{}) {
        set_zero(x);
        return false;
    }

    for (std::size_t k = 0; k < N; ++k) {
        std::size_t pivot = k;
        T pivot_abs = abs_value(lu(k, k));

        for (std::size_t r = k + 1; r < N; ++r) {
            const T candidate_abs = abs_value(lu(r, k));

            if (candidate_abs > pivot_abs) {
                pivot = r;
                pivot_abs = candidate_abs;
            }
        }

        if (pivot_abs <= tolerance * scale) {
            set_zero(x);
            return false;
        }

        if (pivot != k) {
            detail::swap_rows(lu, pivot, k);
            detail::swap_entries(rhs, pivot, k);
        }

        const T pivot_value = lu(k, k);

        for (std::size_t r = k + 1; r < N; ++r) {
            const T factor = lu(r, k) / pivot_value;
            lu(r, k) = T{};

            for (std::size_t c = k + 1; c < N; ++c) {
                lu(r, c) -= factor * lu(k, c);
            }

            rhs[r] -= factor * rhs[k];
        }
    }

    for (std::size_t ii = N; ii-- > 0;) {
        T sum = rhs[ii];

        for (std::size_t c = ii + 1; c < N; ++c) {
            sum -= lu(ii, c) * x[c];
        }

        x[ii] = sum / lu(ii, ii);
    }

    return true;
}

template <MatAnyReadable A, VecAnyReadable B>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (vec_size_v<B> == mat_rows_v<A>) &&
             std::same_as<mat_value_t<A>, vec_value_t<B>> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] inline auto linsolve(
    const A& a,
    const B& b,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;

    Vec<N, T> x{};

    if (!linsolve(a, b, x, tolerance)) {
        throw std::runtime_error{
            "linsolve() failed: matrix is singular or ill-conditioned."
        };
    }

    return x;
}

template <MatAnyReadable A, MatAnyReadable B, MatAnyWritable X>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (mat_rows_v<B> == mat_rows_v<A>) &&
             (mat_rows_v<X> == mat_rows_v<A>) &&
             (mat_cols_v<X> == mat_cols_v<B>) &&
             std::same_as<mat_value_t<A>, mat_value_t<B>> &&
             std::same_as<mat_value_t<A>, mat_value_t<X>> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool linsolve(
    const A& a,
    const B& b,
    X& x,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;
    constexpr std::size_t K = mat_cols_v<B>;

    Mat<N, N, T> lu{a};
    assign(b, x);

    const T scale = detail::max_abs_entry(lu);

    if (scale <= T{}) {
        set_zero(x);
        return false;
    }

    // Gaussian elimination with partial pivoting.
    for (std::size_t k = 0; k < N; ++k) {
        std::size_t pivot = k;
        T pivot_abs = abs_value(lu(k, k));

        for (std::size_t r = k + 1; r < N; ++r) {
            const T candidate_abs = abs_value(lu(r, k));

            if (candidate_abs > pivot_abs) {
                pivot = r;
                pivot_abs = candidate_abs;
            }
        }

        if (pivot_abs <= tolerance * scale) {
            set_zero(x);
            return false;
        }

        if (pivot != k) {
            detail::swap_rows(lu, pivot, k);
            detail::swap_rows(x, pivot, k);
        }

        const T pivot_value = lu(k, k);

        for (std::size_t r = k + 1; r < N; ++r) {
            const T factor = lu(r, k) / pivot_value;
            lu(r, k) = T{};

            for (std::size_t c = k + 1; c < N; ++c) {
                lu(r, c) -= factor * lu(k, c);
            }

            for (std::size_t col = 0; col < K; ++col) {
                x(r, col) -= factor * x(k, col);
            }
        }
    }

    // Back substitution for every RHS column.
    for (std::size_t col = 0; col < K; ++col) {
        for (std::size_t ii = N; ii-- > 0;) {
            T sum = x(ii, col);

            for (std::size_t c = ii + 1; c < N; ++c) {
                sum -= lu(ii, c) * x(c, col);
            }

            x(ii, col) = sum / lu(ii, ii);
        }
    }

    return true;
}

template <MatAnyReadable A, MatAnyReadable B>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (mat_rows_v<B> == mat_rows_v<A>) &&
             std::same_as<mat_value_t<A>, mat_value_t<B>> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] inline auto linsolve(
    const A& a,
    const B& b,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;
    constexpr std::size_t K = mat_cols_v<B>;

    Mat<N, K, T> x{};

    if (!linsolve(a, b, x, tolerance)) {
        throw std::runtime_error{
            "linsolve() failed: matrix is singular or ill-conditioned."
        };
    }

    return x;
}

// -----------------------------------------------------------------------------
// Inverse matrix functions
// -----------------------------------------------------------------------------

template <MatAnyReadable A, MatAnyWritable Out>
    requires (mat_rows_v<A> == 1) &&
             (mat_cols_v<A> == 1) &&
             SameMatShape<A, Out> &&
             SameMatScalar<A, Out> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool inverse(
    const A& a,
    Out& out,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    if (abs_value(a(0, 0)) <= tolerance) {
        set_zero(out);
        return false;
    }

    out(0, 0) = T{1} / a(0, 0);
    return true;
}

template <MatAnyReadable A, MatAnyWritable Out>
    requires (mat_rows_v<A> == 2) &&
             (mat_cols_v<A> == 2) &&
             SameMatShape<A, Out> &&
             SameMatScalar<A, Out> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool inverse(
    const A& a,
    Out& out,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    const T d = determinant(a);
    const T scale = detail::max_abs_entry(a);

    if (scale <= T{}) {
        set_zero(out);
        return false;
    }

    const T det_scale = scale * scale;

    if (abs_value(d) <= tolerance * det_scale) {
        set_zero(out);
        return false;
    }

    const T inv_d = T{1} / d;

    out(0, 0) =  a(1, 1) * inv_d;
    out(0, 1) = -a(0, 1) * inv_d;
    out(1, 0) = -a(1, 0) * inv_d;
    out(1, 1) =  a(0, 0) * inv_d;

    return true;
}

template <MatAnyReadable A, MatAnyWritable Out>
    requires (mat_rows_v<A> == 3) &&
             (mat_cols_v<A> == 3) &&
             SameMatShape<A, Out> &&
             SameMatScalar<A, Out> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool inverse(
    const A& a,
    Out& out,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    const T a00 = a(0, 0);
    const T a01 = a(0, 1);
    const T a02 = a(0, 2);

    const T a10 = a(1, 0);
    const T a11 = a(1, 1);
    const T a12 = a(1, 2);

    const T a20 = a(2, 0);
    const T a21 = a(2, 1);
    const T a22 = a(2, 2);

    const T c00 =  a11 * a22 - a12 * a21;
    const T c01 = -(a10 * a22 - a12 * a20);
    const T c02 =  a10 * a21 - a11 * a20;

    const T c10 = -(a01 * a22 - a02 * a21);
    const T c11 =  a00 * a22 - a02 * a20;
    const T c12 = -(a00 * a21 - a01 * a20);

    const T c20 =  a01 * a12 - a02 * a11;
    const T c21 = -(a00 * a12 - a02 * a10);
    const T c22 =  a00 * a11 - a01 * a10;

    const T d = a00 * c00 + a01 * c01 + a02 * c02;

    const T scale = detail::max_abs_entry(a);

    if (scale <= T{}) {
        set_zero(out);
        return false;
    }

    const T det_scale = scale * scale * scale;

    if (abs_value(d) <= tolerance * det_scale) {
        set_zero(out);
        return false;
    }

    const T inv_d = T{1} / d;

    out(0, 0) = c00 * inv_d;
    out(0, 1) = c10 * inv_d;
    out(0, 2) = c20 * inv_d;

    out(1, 0) = c01 * inv_d;
    out(1, 1) = c11 * inv_d;
    out(1, 2) = c21 * inv_d;

    out(2, 0) = c02 * inv_d;
    out(2, 1) = c12 * inv_d;
    out(2, 2) = c22 * inv_d;

    return true;
}

template <MatAnyReadable A, MatAnyWritable Out>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             (mat_rows_v<A> >= 4) &&
             SameMatShape<A, Out> &&
             SameMatScalar<A, Out> &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] constexpr bool inverse(
    const A& a,
    Out& out,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) noexcept {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;

    Mat<N, N, T> lhs{a};
    Mat<N, N, T> rhs{};

    set_identity(rhs);

    const T scale = detail::max_abs_entry(lhs);

    if (scale <= T{}) {
        set_zero(out);
        return false;
    }

    for (std::size_t k = 0; k < N; ++k) {
        std::size_t pivot = k;
        T pivot_abs = abs_value(lhs(k, k));

        for (std::size_t r = k + 1; r < N; ++r) {
            const T candidate_abs = abs_value(lhs(r, k));

            if (candidate_abs > pivot_abs) {
                pivot = r;
                pivot_abs = candidate_abs;
            }
        }

        if (pivot_abs <= tolerance * scale) {
            set_zero(out);
            return false;
        }

        if (pivot != k) {
            detail::swap_rows(lhs, pivot, k);
            detail::swap_rows(rhs, pivot, k);
        }

        const T inv_pivot = T{1} / lhs(k, k);

        for (std::size_t c = 0; c < N; ++c) {
            lhs(k, c) *= inv_pivot;
            rhs(k, c) *= inv_pivot;
        }

        for (std::size_t r = 0; r < N; ++r) {
            if (r == k) {
                continue;
            }

            const T factor = lhs(r, k);

            if (factor == T{}) {
                continue;
            }

            for (std::size_t c = 0; c < N; ++c) {
                lhs(r, c) -= factor * lhs(k, c);
                rhs(r, c) -= factor * rhs(k, c);
            }
        }
    }

    out = rhs;

    return true;
}

template <MatAnyReadable A>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] inline auto inverse(
    const A& a,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) {
    using T = mat_value_t<A>;

    constexpr std::size_t N = mat_rows_v<A>;

    Mat<N, N, T> out{};

    if (!inverse(a, out, tolerance)) {
        throw std::runtime_error{
            "inverse() failed: matrix is singular or ill-conditioned."
        };
    }

    return out;
}

template <MatAnyReadable A>
    requires (mat_rows_v<A> == mat_cols_v<A>) &&
             std::floating_point<mat_value_t<A>>
[[nodiscard]] inline auto inv(
    const A& a,
    mat_value_t<A> tolerance = default_tolerance<mat_value_t<A>>()
) {
    return inverse(a, tolerance);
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
    scale(m, scalar);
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

template <MatAnyReadable A, MatAnyReadable B>
    requires SameMatShape<A, B> &&
             SameMatScalar<A, B>
[[nodiscard]] constexpr bool operator==(
    const A& a,
    const B& b
) noexcept {
    constexpr std::size_t Size = mat_size_v<A>;

    for (std::size_t i = 0; i < Size; ++i) {
        if (!(a[i] == b[i])) {
            return false;
        }
    }

    return true;
}

template <MatAnyReadable A, MatAnyReadable B>
    requires SameMatShape<A, B> &&
             SameMatScalar<A, B>
[[nodiscard]] constexpr bool operator!=(
    const A& a,
    const B& b
) noexcept {
    return !(a == b);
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