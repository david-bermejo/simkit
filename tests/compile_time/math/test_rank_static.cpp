#include "simkit/math/rank.h"

namespace simkit {

static_assert(requires(
    const Mat<3, 3, double>& M
) {
    { rank(M) } -> std::same_as<std::size_t>;
});

namespace detail {

template <typename T>
[[nodiscard]] constexpr bool rank_static_check() noexcept {
    const Mat<3, 3, T> full_rank{
        T{1}, T{0}, T{0},
        T{0}, T{2}, T{0},
        T{0}, T{0}, T{3}
    };

    const Mat<3, 3, T> rank_two{
        T{1}, T{2}, T{3},
        T{2}, T{4}, T{6},
        T{0}, T{1}, T{0}
    };

    const Mat<3, 3, T> zero{};

    return rank(full_rank) == 3 &&
           rank(rank_two) == 2 &&
           rank(zero) == 0;
}

} // namespace detail

static_assert(detail::rank_static_check<double>());

} // namespace simkit

int main() {
    return 0;
}