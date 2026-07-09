#pragma once

#include <array>
#include <cstddef>
#include <concepts>
#include <cmath>
#include <type_traits>
#include "numeric.h"

namespace simkit {

struct VecTag {};

namespace detail {

template <typename V, std::size_t N, typename T>
concept VecAssignableFrom =
    requires(const V& v, std::size_t i) {
        typename std::remove_cvref_t<V>::vec_tag;
        typename std::remove_cvref_t<V>::value_type;

        { std::remove_cvref_t<V>::size() } -> std::same_as<std::size_t>;
        { v[i] } -> std::convertible_to<T>;
    } &&
    std::same_as<
        typename std::remove_cvref_t<V>::vec_tag,
        VecTag
    > &&
    (std::remove_cvref_t<V>::size() == N) &&
    std::same_as<
        typename std::remove_cvref_t<V>::value_type,
        T
    >;

template <std::size_t N, typename T, typename Src>
constexpr void copy_vec_values(const Src& src, T* dst) noexcept {
    for (std::size_t i = 0; i < N; ++i) {
        dst[i] = src[i];
    }
}

} // namespace detail

// -----------------------------------------------------------------------------
// Vec<N, T>: owning fixed-size vector
// -----------------------------------------------------------------------------

template <std::size_t N, typename T = double>
class Vec {
    static_assert(N > 0, "Vec<N, T> requires N > 0.");

public:
    using value_type = T;
    using vec_tag = VecTag;

    constexpr Vec() noexcept = default;

    template <typename... Args>
    requires (sizeof...(Args) == N && (std::convertible_to<Args, T> && ...))
    constexpr explicit Vec(Args... args) noexcept
        : data_{static_cast<T>(args)...}
    {}

    template <typename Rhs>
        requires detail::VecAssignableFrom<Rhs, N, T> &&
                 (!std::same_as<std::remove_cvref_t<Rhs>, Vec>)
    constexpr explicit Vec(const Rhs& rhs) noexcept {
        detail::copy_vec_values<N, T>(rhs, data_.data());
    }

    constexpr Vec& operator=(const Vec& rhs) noexcept = default;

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
        return data_.data() + N;
    }

    constexpr const T* begin() const noexcept {
        return data_.data();
    }

    constexpr const T* end() const noexcept {
        return data_.data() + N;
    }

    constexpr const T* cbegin() const noexcept {
        return data_.data();
    }

    constexpr const T* cend() const noexcept {
        return data_.data() + N;
    }

    constexpr T& front() noexcept {
        return data_[0];
    }

    constexpr const T& front() const noexcept {
        return data_[0];
    }

    constexpr T& back() noexcept {
        return data_[N - 1];
    }

    constexpr const T& back() const noexcept {
        return data_[N - 1];
    }

    static constexpr std::size_t size() noexcept {
        return N;
    }

    constexpr void set_zero() noexcept {
        for (std::size_t i = 0; i < N; i++) {
            data_[i] = T{};
        }
    }

    constexpr T& x() noexcept requires (N >= 1) {
        return data_[0];
    }

    constexpr T& y() noexcept requires (N >= 2) {
        return data_[1];
    }

    constexpr T& z() noexcept requires (N >= 3) {
        return data_[2];
    }

    constexpr const T& x() const noexcept requires (N >= 1) {
        return data_[0];
    }

    constexpr const T& y() const noexcept requires (N >= 2) {
        return data_[1];
    }

    constexpr const T& z() const noexcept requires (N >= 3) {
        return data_[2];
    }

    template <typename Rhs>
        requires detail::VecAssignableFrom<Rhs, N, T> &&
                 (!std::same_as<std::remove_cvref_t<Rhs>, Vec>)
    constexpr Vec& operator=(const Rhs& rhs) noexcept {
        detail::copy_vec_values<N, T>(rhs, data_.data());
        return *this;
    }

    static constexpr Vec zero() noexcept {
        return Vec{};
    }

    static constexpr Vec filled(T value) noexcept {
        Vec out{};
        
        for (std::size_t i = 0; i < N; i++) {
            out[i] = value;
        }

        return out;
    }

private:
    std::array<T, N> data_{};
};

using Vec2 = Vec<2>;
using Vec3 = Vec<3>;
using Vec4 = Vec<4>;

template <typename T>
using Vec2T = Vec<2, T>;

template <typename T>
using Vec3T = Vec<3, T>;

template <typename T>
using Vec4T = Vec<4, T>;

// -----------------------------------------------------------------------------
// VecView<N, T>: mutable non-owning fixed-size vector view
// -----------------------------------------------------------------------------

template <std::size_t N, typename T = double>
class VecView {
    static_assert(N > 0, "VecView<N, T> requires N > 0.");

public:
    using value_type = T;
    using vec_tag = VecTag;

    explicit constexpr VecView(T* data) noexcept
        : data_{data}
    {}

    explicit constexpr VecView(Vec<N, T>& vec) noexcept
        : data_{vec.data()}
    {}

    constexpr VecView& operator=(const VecView& rhs) noexcept {
        detail::copy_vec_values<N, T>(rhs, data_);
        return *this;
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
        return data_ + N;
    }

    constexpr const T* begin() const noexcept {
        return data_;
    }

    constexpr const T* end() const noexcept {
        return data_ + N;
    }

    constexpr const T* cbegin() const noexcept {
        return data_;
    }

    constexpr const T* cend() const noexcept {
        return data_ + N;
    }

    constexpr T& front() noexcept {
        return data_[0];
    }

    constexpr const T& front() const noexcept {
        return data_[0];
    }

    constexpr T& back() noexcept {
        return data_[N - 1];
    }

    constexpr const T& back() const noexcept {
        return data_[N - 1];
    }

    static constexpr std::size_t size() noexcept {
        return N;
    }

    constexpr void set_zero() noexcept {
        for (std::size_t i = 0; i < N; ++i) {
            data_[i] = T{};
        }
    }

    constexpr T& x() noexcept requires (N >= 1) {
        return data_[0];
    }

    constexpr T& y() noexcept requires (N >= 2) {
        return data_[1];
    }

    constexpr T& z() noexcept requires (N >= 3) {
        return data_[2];
    }

    constexpr const T& x() const noexcept requires (N >= 1) {
        return data_[0];
    }

    constexpr const T& y() const noexcept requires (N >= 2) {
        return data_[1];
    }

    constexpr const T& z() const noexcept requires (N >= 3) {
        return data_[2];
    }

    template <typename Rhs>
        requires detail::VecAssignableFrom<Rhs, N, T> &&
                 (!std::same_as<std::remove_cvref_t<Rhs>, VecView>)
    constexpr VecView& operator=(const Rhs& rhs) noexcept {
        detail::copy_vec_values<N, T>(rhs, data_);
        return *this;
    }

private:
    T* data_;
};

using Vec2View = VecView<2>;
using Vec3View = VecView<3>;
using Vec4View = VecView<4>;

template <typename T>
using Vec2ViewT = VecView<2, T>;

template <typename T>
using Vec3ViewT = VecView<3, T>;

template <typename T>
using Vec4ViewT = VecView<4, T>;

// -----------------------------------------------------------------------------
// VecConstView<N, T>: immutable non-owning fixed-size vector view
// -----------------------------------------------------------------------------

template <std::size_t N, typename T = double>
class VecConstView {
    static_assert(N > 0, "VecConstView<N, T> requires N > 0.");

public:
    using value_type = T;
    using vec_tag = VecTag;

    explicit constexpr VecConstView(const T* data) noexcept
        : data_{data}
    {}

    explicit constexpr VecConstView(const Vec<N, T>& vec) noexcept
        : data_{vec.data()}
    {}

    explicit constexpr VecConstView(const VecView<N, T>& view) noexcept
        : data_{view.data()}
    {}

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
        return data_ + N;
    }

    constexpr const T* cbegin() const noexcept {
        return data_;
    }

    constexpr const T* cend() const noexcept {
        return data_ + N;
    }

    constexpr const T& front() const noexcept {
        return data_[0];
    }

    constexpr const T& back() const noexcept {
        return data_[N - 1];
    }

    static constexpr std::size_t size() noexcept {
        return N;
    }

    constexpr const T& x() const noexcept requires (N >= 1) {
        return data_[0];
    }

    constexpr const T& y() const noexcept requires (N >= 2) {
        return data_[1];
    }

    constexpr const T& z() const noexcept requires (N >= 3) {
        return data_[2];
    }

private:
    const T* data_;
};

using Vec2ConstView = VecConstView<2>;
using Vec3ConstView = VecConstView<3>;
using Vec4ConstView = VecConstView<4>;

template <typename T>
using Vec2ConstViewT = VecConstView<2, T>;

template <typename T>
using Vec3ConstViewT = VecConstView<3, T>;

template <typename T>
using Vec4ConstViewT = VecConstView<4, T>;

// -----------------------------------------------------------------------------
// Vec concepts and traits
// -----------------------------------------------------------------------------

template <typename V>
concept HasVecTraits =
    requires {
        typename std::remove_cvref_t<V>::vec_tag;
        typename std::remove_cvref_t<V>::value_type;

        { std::remove_cvref_t<V>::size() } -> std::same_as<std::size_t>;
    } &&
    std::same_as<
        typename std::remove_cvref_t<V>::vec_tag,
        VecTag
    >;

template <typename V>
using vec_value_t = typename std::remove_cvref_t<V>::value_type;

template <typename V>
inline constexpr std::size_t vec_size_v = std::remove_cvref_t<V>::size();

template <typename V, std::size_t N>
concept VecReadable =
    HasVecTraits<V> &&
    (vec_size_v<V> == N) &&
    requires(const V& v, std::size_t i) {
        { v[i] } -> std::convertible_to<vec_value_t<V>>;
    };

template <typename V, std::size_t N>
concept VecWritable =
    VecReadable<V, N> &&
    requires(V& v, std::size_t i, vec_value_t<V> value) {
        { v[i] } -> std::same_as<vec_value_t<V>&>;
        v[i] = value;
    };

template <typename V>
concept VecAnyReadable =
    HasVecTraits<V> &&
    VecReadable<V, vec_size_v<V>>;

template <typename V>
concept VecAnyWritable =
    HasVecTraits<V> &&
    VecWritable<V, vec_size_v<V>>;

template <typename V>
concept Vec3Readable =
    VecReadable<V, 3> &&
    requires(const V& v) {
        { v.x() } -> std::convertible_to<vec_value_t<V>>;
        { v.y() } -> std::convertible_to<vec_value_t<V>>;
        { v.z() } -> std::convertible_to<vec_value_t<V>>;
    };

template <typename V>
concept Vec3Writable =
    Vec3Readable<V> &&
    requires(V& v, vec_value_t<V> value) {
        { v.x() } -> std::same_as<vec_value_t<V>&>;
        { v.y() } -> std::same_as<vec_value_t<V>&>;
        { v.z() } -> std::same_as<vec_value_t<V>&>;

        v.x() = value;
        v.y() = value;
        v.z() = value;
    };

template <typename A, typename B>
concept SameVecSize =
    HasVecTraits<A> &&
    HasVecTraits<B> &&
    (vec_size_v<A> == vec_size_v<B>);

template <typename A, typename B>
concept SameVecScalar =
    HasVecTraits<A> &&
    HasVecTraits<B> &&
    std::same_as<vec_value_t<A>, vec_value_t<B>>;

template <typename S, typename V>
concept VecScalarCompatible =
    HasVecTraits<V> &&
    std::convertible_to<S, vec_value_t<V>>;

// -----------------------------------------------------------------------------
// Basic Vec operations
// -----------------------------------------------------------------------------

template <VecAnyWritable V>
constexpr void set_zero(V& v) noexcept {
    constexpr std::size_t N = vec_size_v<V>;

    for (std::size_t i = 0; i < N; ++i) {
        v[i] = vec_value_t<V>{};
    }
}

template <VecAnyWritable V, typename S>
    requires VecScalarCompatible<S, V>
constexpr void fill(V& v, S value) noexcept {
    using T = vec_value_t<V>;
    constexpr std::size_t N = vec_size_v<V>;

    const T converted_value = static_cast<T>(value);

    for (std::size_t i = 0; i < N; ++i) {
        v[i] = converted_value;
    }
}

template <VecAnyReadable Src, VecAnyWritable Dst>
    requires SameVecSize<Src, Dst> &&
             SameVecScalar<Src, Dst>
constexpr void assign(const Src& src, Dst& dst) noexcept {
    constexpr std::size_t N = vec_size_v<Src>;

    for (std::size_t i = 0; i < N; ++i) {
        dst[i] = src[i];
    }
}

template <VecAnyReadable A, VecAnyReadable B>
    requires SameVecSize<A, B> &&
             SameVecScalar<A, B>
[[nodiscard]] constexpr vec_value_t<A> squared_distance(
    const A& a,
    const B& b
) noexcept {
    using T = vec_value_t<A>;
    constexpr std::size_t N = vec_size_v<A>;

    T out{};

    for (std::size_t i = 0; i < N; ++i) {
        const T d = a[i] - b[i];
        out += d * d;
    }

    return out;
}

template <VecAnyReadable A, VecAnyReadable B>
    requires SameVecSize<A, B> &&
             SameVecScalar<A, B> &&
             std::floating_point<vec_value_t<A>>
[[nodiscard]] constexpr vec_value_t<A> distance(
    const A& a,
    const B& b
) noexcept {
    return sqrt_value(squared_distance(a, b));
}

template <VecAnyReadable V>
    requires std::floating_point<vec_value_t<V>>
[[nodiscard]] constexpr bool is_finite(const V& v) noexcept {
    constexpr std::size_t N = vec_size_v<V>;

    for (std::size_t i = 0; i < N; ++i) {
        if (!detail::is_finite_scalar(v[i])) {
            return false;
        }
    }

    return true;
}

template <VecAnyReadable A, VecAnyReadable B>
    requires SameVecSize<A, B> &&
             SameVecScalar<A, B> &&
             std::floating_point<vec_value_t<A>>
[[nodiscard]] constexpr bool is_approx(
    const A& a,
    const B& b,
    vec_value_t<A> tolerance = default_tolerance<vec_value_t<A>>()
) noexcept {
    return squared_distance(a, b) <= tolerance * tolerance;
}

template <VecAnyReadable V>
    requires std::floating_point<vec_value_t<V>>
[[nodiscard]] constexpr bool is_normalizable(
    const V& v,
    vec_value_t<V> tolerance = default_tolerance<vec_value_t<V>>()
) noexcept {
    if (!is_finite(v)) {
        return false;
    }

    return norm(v) > tolerance;
}

template <VecAnyReadable A, VecAnyReadable B>
    requires SameVecSize<A, B> &&
             SameVecScalar<A, B>
[[nodiscard]] constexpr vec_value_t<A> dot(const A& a, const B& b) noexcept {
    using T = vec_value_t<A>;
    constexpr std::size_t N = vec_size_v<A>;

    T out{};

    for (std::size_t i = 0; i < N; ++i) {
        out += a[i] * b[i];
    }

    return out;
}

template <VecAnyReadable V>
[[nodiscard]] constexpr vec_value_t<V> squared_norm(const V& v) noexcept {
    return dot(v, v);
}

template <VecAnyReadable V>
    requires std::floating_point<vec_value_t<V>>
[[nodiscard]] constexpr vec_value_t<V> norm(const V& v) noexcept {
    return sqrt_value(squared_norm(v));
}

template <VecAnyReadable A, VecAnyReadable B, VecAnyWritable Out>
    requires SameVecSize<A, B> &&
             SameVecSize<A, Out> &&
             SameVecScalar<A, B> &&
             SameVecScalar<A, Out>
constexpr void add(const A& a, const B& b, Out& out) noexcept {
    constexpr std::size_t N = vec_size_v<A>;

    for (std::size_t i = 0; i < N; ++i) {
        out[i] = a[i] + b[i];
    }
}

template <VecAnyReadable A, VecAnyReadable B, VecAnyWritable Out>
    requires SameVecSize<A, B> &&
             SameVecSize<A, Out> &&
             SameVecScalar<A, B> &&
             SameVecScalar<A, Out>
constexpr void subtract(const A& a, const B& b, Out& out) noexcept {
    constexpr std::size_t N = vec_size_v<A>;

    for (std::size_t i = 0; i < N; ++i) {
        out[i] = a[i] - b[i];
    }
}

template <VecAnyReadable A, VecAnyWritable Out, typename S>
    requires SameVecSize<A, Out> &&
             SameVecScalar<A, Out> &&
             VecScalarCompatible<S, A>
constexpr void scale(const A& a, S scalar, Out& out) noexcept {
    using T = vec_value_t<A>;
    constexpr std::size_t N = vec_size_v<A>;

    const T s = static_cast<T>(scalar);

    for (std::size_t i = 0; i < N; ++i) {
        out[i] = a[i] * s;
    }
}

template <VecAnyWritable V, typename S>
    requires VecScalarCompatible<S, V>
constexpr void scale(V& v, S scalar) noexcept {
    using T = vec_value_t<V>;
    constexpr std::size_t N = vec_size_v<V>;

    const T s = static_cast<T>(scalar);

    for (std::size_t i = 0; i < N; ++i) {
        v[i] *= s;
    }
}

template <VecAnyReadable V, typename S>
    requires VecScalarCompatible<S, V>
[[nodiscard]] constexpr auto scaled(
    const V& v,
    S scalar
) noexcept {
    Vec<vec_size_v<V>, vec_value_t<V>> out{};
    out = v;
    scale(out, scalar);
    return out;
}

template <VecAnyReadable A, VecAnyReadable B, VecAnyWritable Out>
    requires SameVecSize<A, B> &&
             SameVecSize<A, Out> &&
             SameVecScalar<A, B> &&
             SameVecScalar<A, Out>
constexpr void elementwise_multiply(
    const A& a,
    const B& b,
    Out& out
) noexcept {
    constexpr std::size_t N = vec_size_v<A>;

    for (std::size_t i = 0; i < N; ++i) {
        out[i] = a[i] * b[i];
    }
}

template <VecAnyReadable A, VecAnyReadable B>
    requires SameVecSize<A, B> &&
             SameVecScalar<A, B>
[[nodiscard]] constexpr auto elementwise_multiply(
    const A& a,
    const B& b
) noexcept {
    Vec<vec_size_v<A>, vec_value_t<A>> out{};
    elementwise_multiply(a, b, out);
    return out;
}

template <VecAnyReadable A, VecAnyReadable B, VecAnyWritable Out>
    requires SameVecSize<A, B> &&
             SameVecSize<A, Out> &&
             SameVecScalar<A, B> &&
             SameVecScalar<A, Out>
constexpr void elementwise_divide(
    const A& a,
    const B& b,
    Out& out
) noexcept {
    constexpr std::size_t N = vec_size_v<A>;

    for (std::size_t i = 0; i < N; ++i) {
        out[i] = a[i] / b[i];
    }
}

template <VecAnyReadable A, VecAnyReadable B>
    requires SameVecSize<A, B> &&
             SameVecScalar<A, B>
[[nodiscard]] constexpr auto elementwise_divide(
    const A& a,
    const B& b
) noexcept {
    Vec<vec_size_v<A>, vec_value_t<A>> out{};
    elementwise_divide(a, b, out);
    return out;
}

template <VecAnyReadable V>
    requires std::floating_point<vec_value_t<V>>
[[nodiscard]] constexpr bool is_near_zero(
    const V& v,
    vec_value_t<V> tolerance = default_tolerance<vec_value_t<V>>()
) noexcept {
    return squared_norm(v) <= tolerance * tolerance;
}

template <VecAnyWritable V>
    requires std::floating_point<vec_value_t<V>>
[[nodiscard]] constexpr bool normalize(
    V& v,
    vec_value_t<V> tolerance = default_tolerance<vec_value_t<V>>()
) noexcept {
    using T = vec_value_t<V>;

    if (!is_finite(v)) {
        return false;
    }

    const T n = norm(v);

    if (n <= tolerance) {
        set_zero(v);
        return false;
    }

    v *= (T{1} / n);
    return true;
}

template <VecAnyReadable V>
    requires std::floating_point<vec_value_t<V>>
[[nodiscard]] constexpr auto normalized(
    const V& v,
    vec_value_t<V> tolerance = default_tolerance<vec_value_t<V>>()
) noexcept {
    Vec<vec_size_v<V>, vec_value_t<V>> out{};
    out = v;

    (void)normalize(out, tolerance);

    return out;
}

template <Vec3Readable A, Vec3Readable B, Vec3Writable Out>
    requires SameVecScalar<A, B> &&
             SameVecScalar<A, Out>
constexpr void cross(const A& a, const B& b, Out& out) noexcept {
    using T = vec_value_t<A>;

    const T ax = a.x();
    const T ay = a.y();
    const T az = a.z();

    const T bx = b.x();
    const T by = b.y();
    const T bz = b.z();

    out.x() = ay * bz - az * by;
    out.y() = az * bx - ax * bz;
    out.z() = ax * by - ay * bx;
}

template <Vec3Readable A, Vec3Readable B>
    requires SameVecScalar<A, B>
[[nodiscard]] constexpr auto cross(const A& a, const B& b) noexcept {
    using T = vec_value_t<A>;

    return Vec<3, T>{
        a.y() * b.z() - a.z() * b.y(),
        a.z() * b.x() - a.x() * b.z(),
        a.x() * b.y() - a.y() * b.x()
    };
}

template <VecAnyWritable V>
constexpr void clamp(
    V& v,
    vec_value_t<V> lower,
    vec_value_t<V> upper
) noexcept {
    constexpr std::size_t N = vec_size_v<V>;

    for (std::size_t i = 0; i < N; ++i) {
        if (v[i] < lower) {
            v[i] = lower;
        } else if (v[i] > upper) {
            v[i] = upper;
        }
    }
}

template <VecAnyReadable V>
[[nodiscard]] constexpr auto clamped(
    const V& v,
    vec_value_t<V> lower,
    vec_value_t<V> upper
) noexcept {
    Vec<vec_size_v<V>, vec_value_t<V>> out{};
    out = v;
    clamp(out, lower, upper);
    return out;
}

template <VecAnyReadable V>
[[nodiscard]] constexpr vec_value_t<V> min(
    const V& v
) noexcept {
    using T = vec_value_t<V>;
    constexpr std::size_t N = vec_size_v<V>;

    T out = v[0];

    for (std::size_t i = 1; i < N; ++i) {
        if (v[i] < out) {
            out = v[i];
        }
    }

    return out;
}

template <VecAnyReadable V>
[[nodiscard]] constexpr vec_value_t<V> max(
    const V& v
) noexcept {
    using T = vec_value_t<V>;
    constexpr std::size_t N = vec_size_v<V>;

    T out = v[0];

    for (std::size_t i = 1; i < N; ++i) {
        if (v[i] > out) {
            out = v[i];
        }
    }

    return out;
}

template <VecAnyReadable V>
[[nodiscard]] constexpr auto abs(
    const V& v
) noexcept {
    using T = vec_value_t<V>;
    constexpr std::size_t N = vec_size_v<V>;

    Vec<N, T> out{};

    for (std::size_t i = 0; i < N; ++i) {
        out[i] = abs_value(v[i]);
    }

    return out;
}

// -----------------------------------------------------------------------------
// Vec operators
// -----------------------------------------------------------------------------

template <VecAnyReadable A, VecAnyReadable B>
    requires SameVecSize<A, B> &&
             SameVecScalar<A, B>
[[nodiscard]] constexpr auto operator+(const A& a, const B& b) noexcept {
    Vec<vec_size_v<A>, vec_value_t<A>> out{};
    add(a, b, out);
    return out;
}

template <VecAnyReadable A, VecAnyReadable B>
    requires SameVecSize<A, B> &&
             SameVecScalar<A, B>
[[nodiscard]] constexpr auto operator-(const A& a, const B& b) noexcept {
    Vec<vec_size_v<A>, vec_value_t<A>> out{};
    subtract(a, b, out);
    return out;
}

template <VecAnyReadable V>
[[nodiscard]] constexpr auto operator-(const V& v) noexcept {
    using T = vec_value_t<V>;
    constexpr std::size_t N = vec_size_v<V>;

    Vec<N, T> out{};

    for (std::size_t i = 0; i < N; ++i) {
        out[i] = -v[i];
    }

    return out;
}

template <VecAnyReadable V, typename S>
    requires VecScalarCompatible<S, V>
[[nodiscard]] constexpr auto operator*(const V& v, S scalar) noexcept {
    return scaled(v, scalar);
}

template <typename S, VecAnyReadable V>
    requires VecScalarCompatible<S, V>
[[nodiscard]] constexpr auto operator*(S scalar, const V& v) noexcept {
    return v * scalar;
}

template <VecAnyReadable V, typename S>
    requires VecScalarCompatible<S, V>
[[nodiscard]] constexpr auto operator/(const V& v, S scalar) noexcept {
    using T = vec_value_t<V>;

    return scaled(v, T{1} / static_cast<T>(scalar));
}

template <VecAnyWritable Lhs, VecAnyReadable Rhs>
    requires SameVecSize<Lhs, Rhs> &&
             SameVecScalar<Lhs, Rhs>
constexpr Lhs& operator+=(Lhs& lhs, const Rhs& rhs) noexcept {
    constexpr std::size_t N = vec_size_v<Lhs>;

    for (std::size_t i = 0; i < N; ++i) {
        lhs[i] += rhs[i];
    }

    return lhs;
}

template <VecAnyWritable Lhs, VecAnyReadable Rhs>
    requires SameVecSize<Lhs, Rhs> &&
             SameVecScalar<Lhs, Rhs>
constexpr Lhs& operator-=(Lhs& lhs, const Rhs& rhs) noexcept {
    constexpr std::size_t N = vec_size_v<Lhs>;

    for (std::size_t i = 0; i < N; ++i) {
        lhs[i] -= rhs[i];
    }

    return lhs;
}

template <VecAnyWritable V, typename S>
    requires VecScalarCompatible<S, V>
constexpr V& operator*=(V& v, S scalar) noexcept {
    scale(v, scalar);
    return v;
}

template <VecAnyWritable V, typename S>
    requires VecScalarCompatible<S, V>
constexpr V& operator/=(V& v, S scalar) noexcept {
    using T = vec_value_t<V>;
    constexpr std::size_t N = vec_size_v<V>;

    const T s = static_cast<T>(scalar);

    for (std::size_t i = 0; i < N; ++i) {
        v[i] /= s;
    }

    return v;
}

template <VecAnyReadable A, VecAnyReadable B>
    requires SameVecSize<A, B> &&
             SameVecScalar<A, B>
[[nodiscard]] constexpr bool operator==(
    const A& a,
    const B& b
) noexcept {
    constexpr std::size_t N = vec_size_v<A>;

    for (std::size_t i = 0; i < N; ++i) {
        if (!(a[i] == b[i])) {
            return false;
        }
    }

    return true;
}

template <VecAnyReadable A, VecAnyReadable B>
    requires SameVecSize<A, B> &&
             SameVecScalar<A, B>
[[nodiscard]] constexpr bool operator!=(
    const A& a,
    const B& b
) noexcept {
    return !(a == b);
}

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

static_assert(VecReadable<Vec3, 3>);
static_assert(VecWritable<Vec3, 3>);

static_assert(VecReadable<Vec3View, 3>);
static_assert(VecWritable<Vec3View, 3>);

static_assert(VecReadable<Vec3ConstView, 3>);
static_assert(!VecWritable<Vec3ConstView, 3>);

static_assert(Vec3Readable<Vec3>);
static_assert(Vec3Writable<Vec3>);

static_assert(Vec3Readable<Vec3View>);
static_assert(Vec3Writable<Vec3View>);

static_assert(Vec3Readable<Vec3ConstView>);
static_assert(!Vec3Writable<Vec3ConstView>);

} // namespace simkit