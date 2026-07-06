#pragma once

#include "simkit/math/vec.h"
#include "simkit/math/quat.h"
#include "simkit/math/mat.h"

#include <ostream>

namespace simkit {

// -----------------------------------------------------------------------------
// Vec ostream support
// -----------------------------------------------------------------------------

template <std::size_t N, typename T>
std::ostream& operator<<(std::ostream& os, const Vec<N, T>& v) {
    os << '[';

    for (std::size_t i = 0; i < N; ++i) {
        if (i > 0) {
            os << ", ";
        }

        os << v[i];
    }

    os << ']';

    return os;
}

template <std::size_t N, typename T>
std::ostream& operator<<(std::ostream& os, const VecView<N, T>& v) {
    os << '[';

    for (std::size_t i = 0; i < N; ++i) {
        if (i > 0) {
            os << ", ";
        }

        os << v[i];
    }

    os << ']';

    return os;
}

template <std::size_t N, typename T>
std::ostream& operator<<(std::ostream& os, const VecConstView<N, T>& v) {
    os << '[';

    for (std::size_t i = 0; i < N; ++i) {
        if (i > 0) {
            os << ", ";
        }

        os << v[i];
    }

    os << ']';

    return os;
}

// -----------------------------------------------------------------------------
// Quaternion ostream support
// -----------------------------------------------------------------------------

template <typename T>
std::ostream& operator<<(std::ostream& os, const Quaternion<T>& q) {
    os << '['
       << q.w() << ", "
       << q.x() << ", "
       << q.y() << ", "
       << q.z() << ']';

    return os;
}

template <typename T>
std::ostream& operator<<(std::ostream& os, const QuaternionView<T>& q) {
    os << '['
       << q.w() << ", "
       << q.x() << ", "
       << q.y() << ", "
       << q.z() << ']';

    return os;
}

template <typename T>
std::ostream& operator<<(std::ostream& os, const QuaternionConstView<T>& q) {
    os << '['
       << q.w() << ", "
       << q.x() << ", "
       << q.y() << ", "
       << q.z() << ']';

    return os;
}

// -----------------------------------------------------------------------------
// Mat ostream support
// -----------------------------------------------------------------------------

template <std::size_t Rows, std::size_t Cols, typename T>
std::ostream& operator<<(std::ostream& os, const Mat<Rows, Cols, T>& m) {
    os << '[';

    for (std::size_t r = 0; r < Rows; ++r) {
        if (r > 0) {
            os << "; ";
        }

        os << '[';

        for (std::size_t c = 0; c < Cols; ++c) {
            if (c > 0) {
                os << ", ";
            }

            os << m(r, c);
        }

        os << ']';
    }

    os << ']';

    return os;
}

template <std::size_t Rows, std::size_t Cols, typename T>
std::ostream& operator<<(std::ostream& os, const MatView<Rows, Cols, T>& m) {
    os << '[';

    for (std::size_t r = 0; r < Rows; ++r) {
        if (r > 0) {
            os << "; ";
        }

        os << '[';

        for (std::size_t c = 0; c < Cols; ++c) {
            if (c > 0) {
                os << ", ";
            }

            os << m(r, c);
        }

        os << ']';
    }

    os << ']';

    return os;
}

template <std::size_t Rows, std::size_t Cols, typename T>
std::ostream& operator<<(std::ostream& os, const MatConstView<Rows, Cols, T>& m) {
    os << '[';

    for (std::size_t r = 0; r < Rows; ++r) {
        if (r > 0) {
            os << "; ";
        }

        os << '[';

        for (std::size_t c = 0; c < Cols; ++c) {
            if (c > 0) {
                os << ", ";
            }

            os << m(r, c);
        }

        os << ']';
    }

    os << ']';

    return os;
}

} // namespace simkit