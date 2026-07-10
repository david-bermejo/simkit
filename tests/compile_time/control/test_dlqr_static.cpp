#include "simkit/control/dlqr.h"

namespace simkit::control {

static_assert([] {
    const Mat1 A{1.0};
    const Mat1 B{1.0};
    const Mat1 Q{1.0};
    const Mat1 R{1.0};

    const auto result = dlqr(A, B, Q, R, 1e-12, 200);

    if (!result.converged) {
        return false;
    }

    constexpr double expected_P = 1.6180339887498948482;
    constexpr double expected_K = 0.6180339887498948482;

    return abs_value(result.p(0, 0) - expected_P) < 1e-10
        && abs_value(result.k(0, 0) - expected_K) < 1e-10;
}());

} // namespace simkit::control

int main() {
    return 0;
}