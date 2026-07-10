#pragma once

#include "simkit/math/mat.h"

#include <concepts>

namespace simkit::control {

// -----------------------------------------------------------------------------
// Generic control-system matrix concepts
// -----------------------------------------------------------------------------

template <typename AMat>
concept StateMatrix =
    MatAnyReadable<AMat> &&
    (mat_rows_v<AMat> == mat_cols_v<AMat>);

template <typename AMat, typename BMat>
concept StateInputPair =
    StateMatrix<AMat> &&
    MatAnyReadable<BMat> &&
    SameMatScalar<AMat, BMat> &&
    (mat_rows_v<BMat> == mat_rows_v<AMat>);

template <typename AMat, typename CMat>
concept StateOutputPair =
    StateMatrix<AMat> &&
    MatAnyReadable<CMat> &&
    SameMatScalar<AMat, CMat> &&
    (mat_cols_v<CMat> == mat_rows_v<AMat>);

template <typename AMat, typename BMat, typename KMat>
concept StateFeedbackGain =
    StateInputPair<AMat, BMat> &&
    MatAnyReadable<KMat> &&
    SameMatScalar<AMat, KMat> &&
    (mat_rows_v<KMat> == mat_cols_v<BMat>) &&
    (mat_cols_v<KMat> == mat_rows_v<AMat>);

template <typename AMat, typename BMat, typename KMat, typename OutMat>
concept ClosedLoopMatrixOutput =
    StateFeedbackGain<AMat, BMat, KMat> &&
    MatAnyWritable<OutMat> &&
    SameMatScalar<AMat, OutMat> &&
    (mat_rows_v<OutMat> == mat_rows_v<AMat>) &&
    (mat_cols_v<OutMat> == mat_cols_v<AMat>);

// -----------------------------------------------------------------------------
// Weight / Riccati matrix concepts
// -----------------------------------------------------------------------------

template <typename AMat, typename QMat>
concept StateWeightMatrix =
    StateMatrix<AMat> &&
    MatAnyReadable<QMat> &&
    SameMatScalar<AMat, QMat> &&
    (mat_rows_v<QMat> == mat_rows_v<AMat>) &&
    (mat_cols_v<QMat> == mat_cols_v<AMat>);

template <typename BMat, typename RMat>
concept InputWeightMatrix =
    MatAnyReadable<BMat> &&
    MatAnyReadable<RMat> &&
    SameMatScalar<BMat, RMat> &&
    (mat_rows_v<RMat> == mat_cols_v<BMat>) &&
    (mat_cols_v<RMat> == mat_cols_v<BMat>);

template <typename AMat, typename PMat>
concept StateRiccatiMatrix =
    StateMatrix<AMat> &&
    MatAnyWritable<PMat> &&
    SameMatScalar<AMat, PMat> &&
    (mat_rows_v<PMat> == mat_rows_v<AMat>) &&
    (mat_cols_v<PMat> == mat_cols_v<AMat>);

template <typename AMat, typename BMat, typename KMat>
concept StateFeedbackGainOutput =
    StateInputPair<AMat, BMat> &&
    MatAnyWritable<KMat> &&
    SameMatScalar<AMat, KMat> &&
    (mat_rows_v<KMat> == mat_cols_v<BMat>) &&
    (mat_cols_v<KMat> == mat_rows_v<AMat>);

// -----------------------------------------------------------------------------
// Gramian concepts
// -----------------------------------------------------------------------------

template <typename AMat, typename WMat>
concept StateGramianOutput =
    StateMatrix<AMat> &&
    MatAnyWritable<WMat> &&
    SameMatScalar<AMat, WMat> &&
    (mat_rows_v<WMat> == mat_rows_v<AMat>) &&
    (mat_cols_v<WMat> == mat_cols_v<AMat>);

template <typename AMat, typename BMat, typename WMat>
concept ControllabilityGramianOutput =
    StateInputPair<AMat, BMat> &&
    StateGramianOutput<AMat, WMat> &&
    std::floating_point<mat_value_t<AMat>>;

template <typename AMat, typename CMat, typename WMat>
concept ObservabilityGramianOutput =
    StateOutputPair<AMat, CMat> &&
    StateGramianOutput<AMat, WMat> &&
    std::floating_point<mat_value_t<AMat>>;

// -----------------------------------------------------------------------------
// LQR concepts
// -----------------------------------------------------------------------------

template <
    typename AMat,
    typename BMat,
    typename QMat,
    typename RMat
>
concept ContinuousLqrProblem =
    StateInputPair<AMat, BMat> &&
    StateWeightMatrix<AMat, QMat> &&
    InputWeightMatrix<BMat, RMat> &&
    SameMatScalar<AMat, RMat> &&
    std::floating_point<mat_value_t<AMat>>;

template <
    typename AMat,
    typename BMat,
    typename QMat,
    typename RMat,
    typename KMat,
    typename PMat
>
concept ContinuousLqrOutput =
    ContinuousLqrProblem<AMat, BMat, QMat, RMat> &&
    StateFeedbackGainOutput<AMat, BMat, KMat> &&
    StateRiccatiMatrix<AMat, PMat>;

template <
    typename AMat,
    typename BMat,
    typename QMat,
    typename RMat
>
concept DiscreteLqrProblem =
    StateInputPair<AMat, BMat> &&
    StateWeightMatrix<AMat, QMat> &&
    InputWeightMatrix<BMat, RMat> &&
    SameMatScalar<AMat, RMat> &&
    std::floating_point<mat_value_t<AMat>>;

template <
    typename AMat,
    typename BMat,
    typename QMat,
    typename RMat,
    typename KMat,
    typename PMat
>
concept DiscreteLqrOutput =
    DiscreteLqrProblem<AMat, BMat, QMat, RMat> &&
    StateFeedbackGainOutput<AMat, BMat, KMat> &&
    StateRiccatiMatrix<AMat, PMat>;

// -----------------------------------------------------------------------------
// Continuous LQI concepts
// -----------------------------------------------------------------------------

template <typename AMat, typename BMat, typename CIntegratorMat>
concept LqiIntegratorOutput =
    StateInputPair<AMat, BMat> &&
    MatAnyReadable<CIntegratorMat> &&
    SameMatScalar<AMat, CIntegratorMat> &&
    (mat_cols_v<CIntegratorMat> == mat_rows_v<AMat>);

template <
    typename AMat,
    typename BMat,
    typename CIntegratorMat,
    typename QAugMat,
    typename RMat
>
concept ContinuousLqiProblem =
    LqiIntegratorOutput<AMat, BMat, CIntegratorMat> &&

    MatAnyReadable<QAugMat> &&
    MatAnyReadable<RMat> &&

    SameMatScalar<AMat, QAugMat> &&
    SameMatScalar<AMat, RMat> &&

    (mat_rows_v<QAugMat> == mat_rows_v<AMat> + mat_rows_v<CIntegratorMat>) &&
    (mat_cols_v<QAugMat> == mat_rows_v<AMat> + mat_rows_v<CIntegratorMat>) &&

    (mat_rows_v<RMat> == mat_cols_v<BMat>) &&
    (mat_cols_v<RMat> == mat_cols_v<BMat>) &&

    std::floating_point<mat_value_t<AMat>>;

template <
    typename AMat,
    typename BMat,
    typename CIntegratorMat,
    typename QAugMat,
    typename RMat,
    typename KAugMat,
    typename PMat
>
concept ContinuousLqiOutput =
    ContinuousLqiProblem<AMat, BMat, CIntegratorMat, QAugMat, RMat> &&

    MatAnyWritable<KAugMat> &&
    MatAnyWritable<PMat> &&

    SameMatScalar<AMat, KAugMat> &&
    SameMatScalar<AMat, PMat> &&

    (mat_rows_v<KAugMat> == mat_cols_v<BMat>) &&
    (mat_cols_v<KAugMat> == mat_rows_v<AMat> + mat_rows_v<CIntegratorMat>) &&

    (mat_rows_v<PMat> == mat_rows_v<AMat> + mat_rows_v<CIntegratorMat>) &&
    (mat_cols_v<PMat> == mat_rows_v<AMat> + mat_rows_v<CIntegratorMat>);

template <
    typename AMat,
    typename BMat,
    typename CIntegratorMat,
    typename AAugMat,
    typename BAugMat
>
concept ContinuousLqiAugmentedOutput =
    LqiIntegratorOutput<AMat, BMat, CIntegratorMat> &&

    MatAnyWritable<AAugMat> &&
    MatAnyWritable<BAugMat> &&

    SameMatScalar<AMat, AAugMat> &&
    SameMatScalar<AMat, BAugMat> &&

    (mat_rows_v<AAugMat> == mat_rows_v<AMat> + mat_rows_v<CIntegratorMat>) &&
    (mat_cols_v<AAugMat> == mat_rows_v<AMat> + mat_rows_v<CIntegratorMat>) &&

    (mat_rows_v<BAugMat> == mat_rows_v<AMat> + mat_rows_v<CIntegratorMat>) &&
    (mat_cols_v<BAugMat> == mat_cols_v<BMat>);

} // namespace simkit::control