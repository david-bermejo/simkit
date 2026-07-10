#include "simkit/math/mat.h"

namespace simkit {

static_assert(requires(Mat3 a, Mat3ConstView b) {
    a = b;
});

static_assert(requires(Mat3View a, Mat3ConstView b) {
    a = b;
});

static_assert(requires(Mat3 a) {
    det(a);
    inverse(a);
});

static_assert(requires(Mat3 a, Vec3 b) {
    linsolve(a, b);
});

static_assert(requires(Mat3ConstView a) {
    Mat3{a};
});

static_assert(requires(Mat3View a) {
    Mat3{a};
});

static_assert(requires(Vec3ConstView b) {
    Vec3{b};
});

static_assert(requires(Mat3ConstView a, Vec3ConstView b, Vec3 x) {
    linsolve(a, b, x);
});

static_assert(requires(Mat3ConstView a, Mat3 out) {
    inverse(a, out);
});

static_assert(requires(Mat3 A, Mat<3, 2> B, Mat<3, 2> X) {
    linsolve(A, B, X);
});

static_assert(requires(Mat3 A, Mat<3, 2> B) {
    linsolve(A, B);
});

} // namespace simkit

int main() {
    return 0;
}