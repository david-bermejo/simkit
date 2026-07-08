#pragma once

#include "vec.h"
#include "numeric.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <stdexcept>

namespace simkit {

struct QuaternionTag {};

namespace detail {

template <typename Q, typename T>
concept QuaternionAssignableFrom =
    requires(const Q& q) {
        typename std::remove_cvref_t<Q>::quaternion_tag;
        typename std::remove_cvref_t<Q>::value_type;

        { std::remove_cvref_t<Q>::size() } -> std::same_as<std::size_t>;

        { q.w() } -> std::convertible_to<T>;
        { q.x() } -> std::convertible_to<T>;
        { q.y() } -> std::convertible_to<T>;
        { q.z() } -> std::convertible_to<T>;
    } &&
    std::same_as<
        typename std::remove_cvref_t<Q>::quaternion_tag,
        QuaternionTag
    > &&
    (std::remove_cvref_t<Q>::size() == 4) &&
    std::same_as<
        typename std::remove_cvref_t<Q>::value_type,
        T
    >;

template <typename T, typename Src>
constexpr void copy_quat_values(const Src& src, T* dst) noexcept {
    dst[0] = src.w();
    dst[1] = src.x();
    dst[2] = src.y();
    dst[3] = src.z();
}

} // namespace detail

// -----------------------------------------------------------------------------
// Quaternion<T>: owning quaternion
// -----------------------------------------------------------------------------
template <typename T = double>
class Quaternion {
public:
    using value_type = T;
    using quaternion_tag = QuaternionTag;

    constexpr Quaternion() noexcept = default;

    constexpr Quaternion(T w, T x, T y, T z) noexcept
        : data_{w, x, y, z}
    {}

    template <typename Rhs>
        requires detail::QuaternionAssignableFrom<Rhs, T> &&
                (!std::same_as<std::remove_cvref_t<Rhs>, Quaternion>)
    constexpr explicit Quaternion(const Rhs& rhs) noexcept {
        detail::copy_quat_values<T>(rhs, data_.data());
    }

    constexpr Quaternion& operator=(const Quaternion& rhs) noexcept = default;

    template <typename Rhs>
        requires detail::QuaternionAssignableFrom<Rhs, T> &&
                (!std::same_as<std::remove_cvref_t<Rhs>, Quaternion>)
    constexpr Quaternion& operator=(const Rhs& rhs) noexcept {
        detail::copy_quat_values<T>(rhs, data_.data());
        return *this;
    }

    static constexpr std::size_t size() noexcept {
        return 4;
    }

    static constexpr Quaternion identity() noexcept {
        return Quaternion{T{1}, T{}, T{}, T{}};
    }

    static constexpr Quaternion zero() noexcept {
        return Quaternion{T{}, T{}, T{}, T{}};
    }

    template <Vec3Readable V>
        requires std::convertible_to<vec_value_t<V>, T>
    static constexpr Quaternion pure(const V& v) noexcept {
        return Quaternion{
            T{},
            static_cast<T>(v.x()),
            static_cast<T>(v.y()),
            static_cast<T>(v.z())
        };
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
        return data_.data() + 4;
    }

    constexpr const T* begin() const noexcept {
        return data_.data();
    }

    constexpr const T* end() const noexcept {
        return data_.data() + 4;
    }

    constexpr const T* cbegin() const noexcept {
        return data_.data();
    }

    constexpr const T* cend() const noexcept {
        return data_.data() + 4;
    }

    constexpr T& front() noexcept {
        return data_[0];
    }

    constexpr const T& front() const noexcept {
        return data_[0];
    }

    constexpr T& back() noexcept {
        return data_[3];
    }

    constexpr const T& back() const noexcept {
        return data_[3];
    }

    constexpr T& w() noexcept { return data_[0]; }
    constexpr T& x() noexcept { return data_[1]; }
    constexpr T& y() noexcept { return data_[2]; }
    constexpr T& z() noexcept { return data_[3]; }

    constexpr const T& w() const noexcept { return data_[0]; }
    constexpr const T& x() const noexcept { return data_[1]; }
    constexpr const T& y() const noexcept { return data_[2]; }
    constexpr const T& z() const noexcept { return data_[3]; }
    
private:
    std::array<T, 4> data_{T{1}, T{}, T{}, T{}};
};

using Quat = Quaternion<>;

// -----------------------------------------------------------------------------
// QuaternionView<T>: mutable non-owning quaternion view
// -----------------------------------------------------------------------------

template <typename T = double>
class QuaternionView {
public:
    using value_type = T;
    using quaternion_tag = QuaternionTag;

    explicit constexpr QuaternionView(T* data) noexcept
        : data_{data}
    {}

    explicit constexpr QuaternionView(Quaternion<T>& quat) noexcept
        : data_{quat.data()}
    {}

    constexpr QuaternionView& operator=(const QuaternionView& rhs) noexcept {
        detail::copy_quat_values<T>(rhs, data_);
        return *this;
    }

    template <typename Rhs>
        requires detail::QuaternionAssignableFrom<Rhs, T> &&
                (!std::same_as<std::remove_cvref_t<Rhs>, QuaternionView>)
    constexpr QuaternionView& operator=(const Rhs& rhs) noexcept {
        detail::copy_quat_values<T>(rhs, data_);
        return *this;
    }

    static constexpr std::size_t size() noexcept {
        return 4;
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
        return data_ + 4;
    }

    constexpr const T* begin() const noexcept {
        return data_;
    }

    constexpr const T* end() const noexcept {
        return data_ + 4;
    }

    constexpr const T* cbegin() const noexcept {
        return data_;
    }

    constexpr const T* cend() const noexcept {
        return data_ + 4;
    }

    constexpr T& front() noexcept {
        return data_[0];
    }

    constexpr const T& front() const noexcept {
        return data_[0];
    }

    constexpr T& back() noexcept {
        return data_[3];
    }

    constexpr const T& back() const noexcept {
        return data_[3];
    }

    constexpr T& w() noexcept { return data_[0]; }
    constexpr T& x() noexcept { return data_[1]; }
    constexpr T& y() noexcept { return data_[2]; }
    constexpr T& z() noexcept { return data_[3]; }

    constexpr const T& w() const noexcept { return data_[0]; }
    constexpr const T& x() const noexcept { return data_[1]; }
    constexpr const T& y() const noexcept { return data_[2]; }
    constexpr const T& z() const noexcept { return data_[3]; }

private:
    T* data_;
};

using QuatView = QuaternionView<>;

// -----------------------------------------------------------------------------
// QuaternionConstView<T>: immutable non-owning quaternion view
// -----------------------------------------------------------------------------

template <typename T = double>
class QuaternionConstView {
public:
    using value_type = T;
    using quaternion_tag = QuaternionTag;

    explicit constexpr QuaternionConstView(const T* data) noexcept
        : data_{data}
    {}

    explicit constexpr QuaternionConstView(const Quaternion<T>& quat) noexcept
        : data_{quat.data()}
    {}

    explicit constexpr QuaternionConstView(const QuaternionView<T>& quat) noexcept
        : data_{quat.data()}
    {}

    static constexpr std::size_t size() noexcept {
        return 4;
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
        return data_ + 4;
    }

    constexpr const T* cbegin() const noexcept {
        return data_;
    }

    constexpr const T* cend() const noexcept {
        return data_ + 4;
    }

    constexpr const T& front() const noexcept {
        return data_[0];
    }

    constexpr const T& back() const noexcept {
        return data_[3];
    }

    constexpr const T& w() const noexcept { return data_[0]; }
    constexpr const T& x() const noexcept { return data_[1]; }
    constexpr const T& y() const noexcept { return data_[2]; }
    constexpr const T& z() const noexcept { return data_[3]; }

private:
    const T* data_;
};

using QuatConstView = QuaternionConstView<>;

// -----------------------------------------------------------------------------
// Quaternion concepts and traits
// -----------------------------------------------------------------------------

template <typename Q>
concept HasQuaternionTraits =
    requires {
        typename std::remove_cvref_t<Q>::quaternion_tag;
        typename std::remove_cvref_t<Q>::value_type;

        { std::remove_cvref_t<Q>::size() } -> std::same_as<std::size_t>;
    } &&
    std::same_as<
        typename std::remove_cvref_t<Q>::quaternion_tag,
        QuaternionTag
    > &&
    (std::remove_cvref_t<Q>::size() == 4);

template <typename Q>
using quat_value_t = typename std::remove_cvref_t<Q>::value_type;

template <typename Q>
concept QuaternionReadable =
    HasQuaternionTraits<Q> &&
    requires(const Q& q) {
        { q.w() } -> std::convertible_to<quat_value_t<Q>>;
        { q.x() } -> std::convertible_to<quat_value_t<Q>>;
        { q.y() } -> std::convertible_to<quat_value_t<Q>>;
        { q.z() } -> std::convertible_to<quat_value_t<Q>>;
        { q[0] } -> std::convertible_to<quat_value_t<Q>>;
    };

template <typename Q>
concept QuaternionWritable =
    QuaternionReadable<Q> &&
    requires(Q& q, quat_value_t<Q> value) {
        { q.w() } -> std::same_as<quat_value_t<Q>&>;
        { q.x() } -> std::same_as<quat_value_t<Q>&>;
        { q.y() } -> std::same_as<quat_value_t<Q>&>;
        { q.z() } -> std::same_as<quat_value_t<Q>&>;
        { q[0] } -> std::same_as<quat_value_t<Q>&>;

        q.w() = value;
        q.x() = value;
        q.y() = value;
        q.z() = value;
        q[0] = value;
    };

template <typename Q>
concept QuaternionAnyReadable =
    HasQuaternionTraits<Q> &&
    QuaternionReadable<Q>;

template <typename Q>
concept QuaternionAnyWritable =
    HasQuaternionTraits<Q> &&
    QuaternionWritable<Q>;

template <typename A, typename B>
concept SameQuaternionScalar =
    HasQuaternionTraits<A> &&
    HasQuaternionTraits<B> &&
    std::same_as<quat_value_t<A>, quat_value_t<B>>;

template <typename S, typename Q>
concept QuaternionScalarCompatible =
    HasQuaternionTraits<Q> &&
    std::convertible_to<S, quat_value_t<Q>>;

// -----------------------------------------------------------------------------
// Basic quaternion operations
// -----------------------------------------------------------------------------

template <QuaternionWritable Q>
constexpr void set_identity(Q& q) noexcept {
    using T = quat_value_t<Q>;

    q.w() = T{1};
    q.x() = T{};
    q.y() = T{};
    q.z() = T{};
}

template <QuaternionWritable Q>
constexpr void set_zero(Q& q) noexcept {
    using T = quat_value_t<Q>;

    q.w() = T{};
    q.x() = T{};
    q.y() = T{};
    q.z() = T{};
}

template <QuaternionReadable Src, QuaternionWritable Dst>
    requires SameQuaternionScalar<Src, Dst>
constexpr void assign(const Src& src, Dst& dst) noexcept {
    dst.w() = src.w();
    dst.x() = src.x();
    dst.y() = src.y();
    dst.z() = src.z();
}

template <QuaternionReadable A, QuaternionReadable B>
    requires SameQuaternionScalar<A, B>
[[nodiscard]] constexpr quat_value_t<A> dot(
    const A& a,
    const B& b
) noexcept {
    return a.w() * b.w()
         + a.x() * b.x()
         + a.y() * b.y()
         + a.z() * b.z();
}

template <QuaternionReadable Q>
[[nodiscard]] constexpr quat_value_t<Q> squared_norm(const Q& q) noexcept {
    return q.w() * q.w()
         + q.x() * q.x()
         + q.y() * q.y()
         + q.z() * q.z();
}

template <QuaternionReadable Q>
    requires std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline quat_value_t<Q> norm(const Q& q) noexcept {
    using std::sqrt;
    return sqrt(squared_norm(q));
}

template <QuaternionReadable Q>
    requires std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline bool is_finite(const Q& q) noexcept {
    return std::isfinite(q.w()) &&
           std::isfinite(q.x()) &&
           std::isfinite(q.y()) &&
           std::isfinite(q.z());
}

template <QuaternionReadable Q>
    requires std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline bool is_near_zero(
    const Q& q,
    quat_value_t<Q> tolerance = default_tolerance<quat_value_t<Q>>()
) noexcept {
    return squared_norm(q) <= tolerance * tolerance;
}

template <QuaternionReadable Q>
    requires std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline bool is_normalizable(
    const Q& q,
    quat_value_t<Q> tolerance = default_tolerance<quat_value_t<Q>>()
) noexcept {
    if (!is_finite(q)) {
        return false;
    }

    return squared_norm(q) > tolerance * tolerance;
}

template <QuaternionReadable Q>
    requires std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline bool is_unit(
    const Q& q,
    quat_value_t<Q> tolerance = default_tolerance<quat_value_t<Q>>()
) noexcept {
    using T = quat_value_t<Q>;

    if (!is_finite(q)) {
        return false;
    }

    const T n2 = squared_norm(q);
    const T error = n2 > T{1} ? n2 - T{1} : T{1} - n2;

    return error <= tolerance;
}

template <QuaternionReadable Q>
    requires std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline bool is_identity(
    const Q& q,
    quat_value_t<Q> tolerance = default_tolerance<quat_value_t<Q>>()
) noexcept {
    using T = quat_value_t<Q>;

    return is_finite(q) &&
           ((q.w() - T{1}) * (q.w() - T{1}) +
            q.x() * q.x() +
            q.y() * q.y() +
            q.z() * q.z()) <= tolerance * tolerance;
}

template <QuaternionWritable Q>
    requires std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline bool normalize(
    Q& q,
    quat_value_t<Q> tolerance = default_tolerance<quat_value_t<Q>>()
) noexcept {
    using T = quat_value_t<Q>;

    if (!is_normalizable(q, tolerance)) {
        set_identity(q);
        return false;
    }

    const T inv_n = T{1} / norm(q);

    q.w() *= inv_n;
    q.x() *= inv_n;
    q.y() *= inv_n;
    q.z() *= inv_n;

    return true;
}

template <QuaternionReadable Q>
    requires std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline auto normalized(
    const Q& q,
    quat_value_t<Q> tolerance = default_tolerance<quat_value_t<Q>>()
) {
    Quaternion<quat_value_t<Q>> out{};
    out = q;

    if (!normalize(out, tolerance)) {
        throw std::runtime_error{
            "normalized() failed: quaternion is not normalizable."
        };
    }

    return out;
}

template <QuaternionReadable Q>
    requires std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline auto normalized_or_identity(
    const Q& q,
    quat_value_t<Q> tolerance = default_tolerance<quat_value_t<Q>>()
) noexcept {
    Quaternion<quat_value_t<Q>> out{};
    out = q;

    (void)normalize(out, tolerance);

    return out;
}

template <QuaternionWritable Q>
constexpr void canonicalize(Q& q) noexcept {
    if (q.w() < quat_value_t<Q>{}) {
        q.w() = -q.w();
        q.x() = -q.x();
        q.y() = -q.y();
        q.z() = -q.z();
    }
}

template <QuaternionReadable Q>
[[nodiscard]] constexpr auto canonicalized(const Q& q) noexcept {
    Quaternion<quat_value_t<Q>> out{};
    out = q;
    canonicalize(out);
    return out;
}

template <QuaternionReadable Q, QuaternionWritable Out>
    requires SameQuaternionScalar<Q, Out>
constexpr void conjugate(const Q& q, Out& out) noexcept {
    out.w() = q.w();
    out.x() = -q.x();
    out.y() = -q.y();
    out.z() = -q.z();
}

template <QuaternionReadable Q>
[[nodiscard]] constexpr auto conjugate(const Q& q) noexcept {
    using T = quat_value_t<Q>;

    return Quaternion<T>{
        q.w(),
        -q.x(),
        -q.y(),
        -q.z()
    };
}

template <QuaternionReadable Q, QuaternionWritable Out>
    requires SameQuaternionScalar<Q, Out> &&
             std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline bool inverse(
    const Q& q,
    Out& out,
    quat_value_t<Q> tolerance = default_tolerance<quat_value_t<Q>>()
) noexcept {
    using T = quat_value_t<Q>;

    if (!is_finite(q)) {
        set_identity(out);
        return false;
    }

    const T n2 = squared_norm(q);

    if (n2 <= tolerance * tolerance) {
        set_identity(out);
        return false;
    }

    const T inv_n2 = T{1} / n2;

    out.w() =  q.w() * inv_n2;
    out.x() = -q.x() * inv_n2;
    out.y() = -q.y() * inv_n2;
    out.z() = -q.z() * inv_n2;

    return true;
}

template <QuaternionReadable Q>
    requires std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline auto inverse(
    const Q& q,
    quat_value_t<Q> tolerance = default_tolerance<quat_value_t<Q>>()
) {
    Quaternion<quat_value_t<Q>> out{};

    const bool ok = inverse(q, out, tolerance);

    if (!ok) {
        throw std::runtime_error{
            "inverse() failed: quaternion norm is below tolerance."
        };
    }

    return out;
}

template <QuaternionReadable Q>
    requires std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline auto inv(
    const Q& q,
    quat_value_t<Q> tolerance = default_tolerance<quat_value_t<Q>>()
) {
    return inverse(q, tolerance);
}

template <QuaternionReadable A, QuaternionReadable B, QuaternionWritable Out>
    requires SameQuaternionScalar<A, B> &&
             SameQuaternionScalar<A, Out>
constexpr void add(const A& a, const B& b, Out& out) noexcept {
    out.w() = a.w() + b.w();
    out.x() = a.x() + b.x();
    out.y() = a.y() + b.y();
    out.z() = a.z() + b.z();
}

template <QuaternionReadable A, QuaternionReadable B, QuaternionWritable Out>
    requires SameQuaternionScalar<A, B> &&
             SameQuaternionScalar<A, Out>
constexpr void subtract(const A& a, const B& b, Out& out) noexcept {
    out.w() = a.w() - b.w();
    out.x() = a.x() - b.x();
    out.y() = a.y() - b.y();
    out.z() = a.z() - b.z();
}

template <QuaternionReadable A, QuaternionReadable B, QuaternionWritable Out>
    requires SameQuaternionScalar<A, B> &&
             SameQuaternionScalar<A, Out>
constexpr void multiply(const A& a, const B& b, Out& out) noexcept {
    using T = quat_value_t<A>;

    const T aw = a.w();
    const T ax = a.x();
    const T ay = a.y();
    const T az = a.z();

    const T bw = b.w();
    const T bx = b.x();
    const T by = b.y();
    const T bz = b.z();

    out.w() = aw*bw - ax*bx - ay*by - az*bz;
    out.x() = aw*bx + ax*bw + ay*bz - az*by;
    out.y() = aw*by - ax*bz + ay*bw + az*bx;
    out.z() = aw*bz + ax*by - ay*bx + az*bw;
}

template <QuaternionReadable A, QuaternionReadable B>
    requires SameQuaternionScalar<A, B>
[[nodiscard]] constexpr auto multiply(const A& a, const B& b) noexcept {
    using T = quat_value_t<A>;

    const T aw = a.w();
    const T ax = a.x();
    const T ay = a.y();
    const T az = a.z();

    const T bw = b.w();
    const T bx = b.x();
    const T by = b.y();
    const T bz = b.z();

    return Quaternion<T>{
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw
    };
}

template <QuaternionReadable Q, QuaternionWritable Out, typename S>
    requires SameQuaternionScalar<Q, Out> &&
             QuaternionScalarCompatible<S, Q>
constexpr void scale(const Q& q, S scalar, Out& out) noexcept {
    using T = quat_value_t<Q>;

    const T s = static_cast<T>(scalar);

    out.w() = q.w() * s;
    out.x() = q.x() * s;
    out.y() = q.y() * s;
    out.z() = q.z() * s;
}

template <QuaternionWritable Q, typename S>
    requires QuaternionScalarCompatible<S, Q>
constexpr void scale(Q& q, S scalar) noexcept {
    using T = quat_value_t<Q>;

    const T s = static_cast<T>(scalar);

    q.w() *= s;
    q.x() *= s;
    q.y() *= s;
    q.z() *= s;
}

template <QuaternionReadable Q, typename S>
    requires QuaternionScalarCompatible<S, Q>
[[nodiscard]] constexpr auto scaled(
    const Q& q,
    S scalar
) noexcept {
    Quaternion<quat_value_t<Q>> out{};
    scale(q, scalar, out);
    return out;
}

// q_dot = 1/2 * q ⊗ [0, omega_body]
// Convention: q maps body -> inertial/world, omega_body is expressed in body axes.
template <QuaternionReadable Q, Vec3Readable W, QuaternionWritable QDot>
    requires std::same_as<quat_value_t<Q>, vec_value_t<W>> &&
             SameQuaternionScalar<Q, QDot>
constexpr void derivative_body_rates(
    const Q& q,
    const W& omega_body,
    QDot& q_dot
) noexcept {
    using T = quat_value_t<Q>;

    const T p = omega_body.x();
    const T q_rate = omega_body.y();
    const T r = omega_body.z();

    q_dot.w() = T{0.5} * (-q.x()*p      - q.y()*q_rate - q.z()*r);
    q_dot.x() = T{0.5} * ( q.w()*p      + q.y()*r      - q.z()*q_rate);
    q_dot.y() = T{0.5} * ( q.w()*q_rate - q.x()*r      + q.z()*p);
    q_dot.z() = T{0.5} * ( q.w()*r      + q.x()*q_rate - q.y()*p);
}

// q_dot = 1/2 * [0, omega_inertial] ⊗ q
// Convention: q maps body/local -> world/inertial,
// omega_inertial is expressed in world/inertial axes.
template <QuaternionReadable Q, Vec3Readable W, QuaternionWritable QDot>
    requires std::same_as<quat_value_t<Q>, vec_value_t<W>> &&
             SameQuaternionScalar<Q, QDot>
constexpr void derivative_inertial_rates(
    const Q& q,
    const W& omega_inertial,
    QDot& q_dot
) noexcept {
    using T = quat_value_t<Q>;

    const T p = omega_inertial.x();
    const T q_rate = omega_inertial.y();
    const T r = omega_inertial.z();

    q_dot.w() = T{0.5} * (-p*q.x()      - q_rate*q.y() - r*q.z());
    q_dot.x() = T{0.5} * ( p*q.w()      + q_rate*q.z() - r*q.y());
    q_dot.y() = T{0.5} * (-p*q.z()      + q_rate*q.w() + r*q.x());
    q_dot.z() = T{0.5} * ( p*q.y()      - q_rate*q.x() + r*q.w());
}

// Convention: q maps body/local -> world/inertial.
template <QuaternionReadable Q, Vec3Readable V, Vec3Writable Out>
    requires std::same_as<quat_value_t<Q>, vec_value_t<V>> &&
             std::same_as<quat_value_t<Q>, vec_value_t<Out>>
constexpr void rotate(const Q& q, const V& v, Out& out) noexcept {
    using T = quat_value_t<Q>;

    const T q0 = q.w();
    const T q1 = q.x();
    const T q2 = q.y();
    const T q3 = q.z();

    const T vx = v.x();
    const T vy = v.y();
    const T vz = v.z();

    out.x() =
        (T{1} - T{2}*(q2*q2 + q3*q3)) * vx
      + (T{2}*(q1*q2 - q0*q3))        * vy
      + (T{2}*(q1*q3 + q0*q2))        * vz;

    out.y() =
        (T{2}*(q1*q2 + q0*q3))        * vx
      + (T{1} - T{2}*(q1*q1 + q3*q3)) * vy
      + (T{2}*(q2*q3 - q0*q1))        * vz;

    out.z() =
        (T{2}*(q1*q3 - q0*q2))        * vx
      + (T{2}*(q2*q3 + q0*q1))        * vy
      + (T{1} - T{2}*(q1*q1 + q2*q2)) * vz;
}

template <QuaternionReadable Q, Vec3Readable V>
    requires std::same_as<quat_value_t<Q>, vec_value_t<V>>
[[nodiscard]] constexpr auto rotate(const Q& q, const V& v) noexcept {
    Vec<3, quat_value_t<Q>> out{};
    rotate(q, v, out);
    return out;
}

// Inverse rotation = R(q)^T v.
template <QuaternionReadable Q, Vec3Readable V, Vec3Writable Out>
    requires std::same_as<quat_value_t<Q>, vec_value_t<V>> &&
             std::same_as<quat_value_t<Q>, vec_value_t<Out>>
constexpr void inverse_rotate(const Q& q, const V& v, Out& out) noexcept {
    using T = quat_value_t<Q>;

    const T q0 = q.w();
    const T q1 = q.x();
    const T q2 = q.y();
    const T q3 = q.z();

    const T vx = v.x();
    const T vy = v.y();
    const T vz = v.z();

    const T r00 = T{1} - T{2}*(q2*q2 + q3*q3);
    const T r01 = T{2}*(q1*q2 - q0*q3);
    const T r02 = T{2}*(q1*q3 + q0*q2);

    const T r10 = T{2}*(q1*q2 + q0*q3);
    const T r11 = T{1} - T{2}*(q1*q1 + q3*q3);
    const T r12 = T{2}*(q2*q3 - q0*q1);

    const T r20 = T{2}*(q1*q3 - q0*q2);
    const T r21 = T{2}*(q2*q3 + q0*q1);
    const T r22 = T{1} - T{2}*(q1*q1 + q2*q2);

    out.x() = r00*vx + r10*vy + r20*vz;
    out.y() = r01*vx + r11*vy + r21*vz;
    out.z() = r02*vx + r12*vy + r22*vz;
}

template <QuaternionReadable Q, Vec3Readable V>
    requires std::same_as<quat_value_t<Q>, vec_value_t<V>>
[[nodiscard]] constexpr auto inverse_rotate(const Q& q, const V& v) noexcept {
    Vec<3, quat_value_t<Q>> out{};
    inverse_rotate(q, v, out);
    return out;
}

template <Vec3Readable Axis>
    requires std::floating_point<vec_value_t<Axis>>
[[nodiscard]] inline auto from_axis_angle(
    const Axis& axis,
    vec_value_t<Axis> angle,
    vec_value_t<Axis> tolerance = default_tolerance<vec_value_t<Axis>>()
) noexcept {
    using T = vec_value_t<Axis>;

    Vec<3, T> unit_axis = normalized(axis, tolerance);

    if (is_near_zero(unit_axis, tolerance)) {
        return Quaternion<T>::identity();
    }

    const T half_angle = T{0.5} * angle;
    const T s = std::sin(half_angle);

    return Quaternion<T>{
        std::cos(half_angle),
        unit_axis.x() * s,
        unit_axis.y() * s,
        unit_axis.z() * s
    };
}

template <Vec3Readable R>
    requires std::floating_point<vec_value_t<R>>
[[nodiscard]] inline auto from_rotation_vector(
    const R& rotation_vector,
    vec_value_t<R> tolerance = default_tolerance<vec_value_t<R>>()
) noexcept {
    using T = vec_value_t<R>;

    const T angle = norm(rotation_vector);

    if (angle <= tolerance) {
        return Quaternion<T>::identity();
    }

    return from_axis_angle(rotation_vector / angle, angle, tolerance);
}

template <QuaternionReadable Q>
    requires std::floating_point<quat_value_t<Q>>
[[nodiscard]] inline auto rotation_vector(
    const Q& q,
    quat_value_t<Q> tolerance = default_tolerance<quat_value_t<Q>>()
) noexcept {
    using T = quat_value_t<Q>;

    Quaternion<T> unit_q = normalized(q, tolerance);
    canonicalize(unit_q);

    const T vector_norm = std::sqrt(
        unit_q.x() * unit_q.x() +
        unit_q.y() * unit_q.y() +
        unit_q.z() * unit_q.z()
    );

    if (vector_norm <= tolerance) {
        return Vec<3, T>::zero();
    }

    const T angle = T{2} * std::atan2(vector_norm, unit_q.w());
    const T scale = angle / vector_norm;

    return Vec<3, T>{
        unit_q.x() * scale,
        unit_q.y() * scale,
        unit_q.z() * scale
    };
}

// -----------------------------------------------------------------------------
// Quaternion operators
// -----------------------------------------------------------------------------

template <QuaternionReadable A, QuaternionReadable B>
    requires SameQuaternionScalar<A, B>
[[nodiscard]] constexpr auto operator+(const A& a, const B& b) noexcept {
    Quaternion<quat_value_t<A>> out{};
    add(a, b, out);
    return out;
}

template <QuaternionReadable A, QuaternionReadable B>
    requires SameQuaternionScalar<A, B>
[[nodiscard]] constexpr auto operator-(const A& a, const B& b) noexcept {
    Quaternion<quat_value_t<A>> out{};
    subtract(a, b, out);
    return out;
}

template <QuaternionReadable Q>
[[nodiscard]] constexpr auto operator-(const Q& q) noexcept {
    return Quaternion<quat_value_t<Q>>{
        -q.w(),
        -q.x(),
        -q.y(),
        -q.z()
    };
}

template <QuaternionWritable Lhs, QuaternionReadable Rhs>
    requires SameQuaternionScalar<Lhs, Rhs>
constexpr Lhs& operator+=(Lhs& lhs, const Rhs& rhs) noexcept {
    lhs.w() += rhs.w();
    lhs.x() += rhs.x();
    lhs.y() += rhs.y();
    lhs.z() += rhs.z();
    return lhs;
}

template <QuaternionWritable Lhs, QuaternionReadable Rhs>
    requires SameQuaternionScalar<Lhs, Rhs>
constexpr Lhs& operator-=(Lhs& lhs, const Rhs& rhs) noexcept {
    lhs.w() -= rhs.w();
    lhs.x() -= rhs.x();
    lhs.y() -= rhs.y();
    lhs.z() -= rhs.z();
    return lhs;
}

template <QuaternionReadable A, QuaternionReadable B>
    requires SameQuaternionScalar<A, B>
[[nodiscard]] constexpr auto operator*(const A& a, const B& b) noexcept {
    return multiply(a, b);
}

template <QuaternionReadable Q, typename S>
    requires QuaternionScalarCompatible<S, Q>
[[nodiscard]] constexpr auto operator*(const Q& q, S scalar) noexcept {
    return scaled(q, scalar);
}

template <typename S, QuaternionReadable Q>
    requires QuaternionScalarCompatible<S, Q>
[[nodiscard]] constexpr auto operator*(S scalar, const Q& q) noexcept {
    return q * scalar;
}

template <QuaternionReadable Q, typename S>
    requires QuaternionScalarCompatible<S, Q>
[[nodiscard]] constexpr auto operator/(const Q& q, S scalar) noexcept {
    using T = quat_value_t<Q>;

    const T s = static_cast<T>(scalar);

    return Quaternion<T>{
        q.w() / s,
        q.x() / s,
        q.y() / s,
        q.z() / s
    };
}

template <QuaternionWritable Q, typename S>
    requires QuaternionScalarCompatible<S, Q>
constexpr Q& operator*=(Q& q, S scalar) noexcept {
    scale(q, scalar);
    return q;
}

template <QuaternionWritable Q, typename S>
    requires QuaternionScalarCompatible<S, Q>
constexpr Q& operator/=(Q& q, S scalar) noexcept {
    using T = quat_value_t<Q>;

    const T s = static_cast<T>(scalar);

    q.w() /= s;
    q.x() /= s;
    q.y() /= s;
    q.z() /= s;

    return q;
}

template <QuaternionReadable A, QuaternionReadable B>
    requires SameQuaternionScalar<A, B>
[[nodiscard]] constexpr bool operator==(
    const A& a,
    const B& b
) noexcept {
    return a.w() == b.w() &&
           a.x() == b.x() &&
           a.y() == b.y() &&
           a.z() == b.z();
}

template <QuaternionReadable A, QuaternionReadable B>
    requires SameQuaternionScalar<A, B>
[[nodiscard]] constexpr bool operator!=(
    const A& a,
    const B& b
) noexcept {
    return !(a == b);
}

template <QuaternionReadable A, QuaternionReadable B>
    requires SameQuaternionScalar<A, B> &&
             std::floating_point<quat_value_t<A>>
[[nodiscard]] inline bool is_approx(
    const A& a,
    const B& b,
    quat_value_t<A> tolerance = default_tolerance<quat_value_t<A>>()
) noexcept {
    using T = quat_value_t<A>;

    const T dw = a.w() - b.w();
    const T dx = a.x() - b.x();
    const T dy = a.y() - b.y();
    const T dz = a.z() - b.z();

    return dw*dw + dx*dx + dy*dy + dz*dz <= tolerance * tolerance;
}

template <QuaternionReadable A, QuaternionReadable B>
    requires SameQuaternionScalar<A, B> &&
             std::floating_point<quat_value_t<A>>
[[nodiscard]] inline bool represents_same_rotation(
    const A& a,
    const B& b,
    quat_value_t<A> tolerance = default_tolerance<quat_value_t<A>>()
) noexcept {
    using T = quat_value_t<A>;

    const T d = dot(a, b);
    const T ad = d >= T{} ? d : -d;

    return (T{1} - ad) <= tolerance;
}

// -----------------------------------------------------------------------------
// Static checks
// -----------------------------------------------------------------------------

static_assert(QuaternionReadable<Quat>);
static_assert(QuaternionWritable<Quat>);

static_assert(QuaternionReadable<QuatView>);
static_assert(QuaternionWritable<QuatView>);

static_assert(QuaternionReadable<QuatConstView>);
static_assert(!QuaternionWritable<QuatConstView>);

} // namespace simkit