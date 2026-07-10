#include <simkit/math/mat.h>
#include <simkit/control/state_space.h>
#include <simkit/control/lqr.h>
#include <simkit/control/closed_loop.h>
#include <simkit/control/analysis.h>
#include <simkit/control/gramian.h>

using namespace simkit;
using namespace simkit::control;

int main() {
    const auto sys = ss(
        Mat<2, 2>{
            0.0, 1.0,
        -2.0, -0.5
        },
        Mat<2, 1>{
            0.0,
            1.0
        },
        Mat<1, 2>{
            1.0, 0.0
        }
    );

    const Mat<2, 2> Q{
        10.0, 0.0,
        0.0, 1.0
    };

    const Mat<1, 1> R{
        1.0
    };

    const auto lqr_result = lqr_continuous(sys, Q, R);
    const auto Acl = closed_loop_matrix(sys, lqr_result.k);

    const bool ctrb = is_controllable(sys);
    const bool obsv = is_observable(sys);

    const auto Wc = controllability_gramian_continuous(sys);
    const auto Wo = observability_gramian_continuous(sys);

    return 0;
}