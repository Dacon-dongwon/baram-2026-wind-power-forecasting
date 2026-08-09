"""조건부 결정규칙 검증 (설계서 12 M12).

**이 파일이 지키는 계약은 셋이다.**

1. 기대 이득이 **계단을 정확히 적분**한다 — 구간별 균등 복원의 닫힌 형태가 독립적인
   구간 분해 적분과 `1e-12` 안에서 같다. 근사 오차가 있으면 argmax가 계단 경계에서
   튀고, 그 오차는 fold 점수에 조용히 섞인다.
2. 결정 규칙이 **행 간 연산을 하지 않는다** — 묶음 크기를 바꿔도 같은 값이 나온다.
3. `WindowDesign` 경로가 `run_window_pooled()`과 **비트 단위로 같은 예측**을 낸다.
   설계서 12 4.3절이 조립을 떼어 낸 것은 시간 때문이고, 계산이 갈리면 그 절약이
   재현 게이트를 무너뜨린다.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

from baram.calibration import BIAS_GRID
from baram.calibration import band_transition
from baram.calibration import fit_bias_metric
from baram.calibration import normalized_terms
from baram.decision import ALPHAS
from baram.decision import DECISION_GRID
from baram.decision import RowDistribution
from baram.decision import band_transition_between
from baram.decision import build_window_design
from baram.decision import decide
from baram.decision import expected_utility
from baram.decision import fit_pooled_values
from baram.decision import location_scale_distribution
from baram.decision import monotone_quantiles
from baram.decision import optimal_shift
from baram.decision import predict_capacity
from baram.decision import quantile_curve_distribution
from baram.decision import scored_mean_actual
from baram.decision import scored_rows
from baram.decision import stacked_values
from baram.decision import standardized_quantiles
from baram.feature_config import get_feature_set
from baram.folds import TRAIN_WINDOWS
from baram.gbm import run_window_pooled
from baram.metrics import CAPACITY_KWH
from baram.metrics import EVALUATION_RATIO
from baram.metrics import TARGET_COLS

from test_gbm import PREDICT_START
from test_gbm import TINY_WINDOW
from test_gbm import TRAIN_START
from test_gbm import makeLabels
from test_gbm import makeTree
from test_gbm import pooledEnvFixture  # noqa: F401  — fixture를 이 모듈로 들여온다


# --------------------------------------------------------------------------------------
# 참조 구현 — 매듭을 넣은 구간 분해 적분 (정확)
# --------------------------------------------------------------------------------------


def referenceUtility(edges, masses, point, mu, *, lower=EVALUATION_RATIO):
  """`u(p)` 기대값을 **구간 분해로 직접** 적분한다. 구현과 독립된 경로다.

  피적분함수는 구간 경계·계단 경계(`p ± 0.06`, `p ± 0.08`)·꺾임점(`p`)·채점 하한을
  전부 매듭으로 넣으면 매듭 사이에서 `y`의 **1차 함수 × 상수 밀도**가 되므로 사다리꼴이
  정확하다. 촘촘한 균등 격자로 적분하면 불연속마다 `O(h)` 오차가 남아 구현의 정확도를
  검증할 수 없다 — 참조 쪽이 더 부정확해진다.
  """
  low, high = float(edges[0]), float(edges[-1])
  knots = set(float(edge) for edge in edges)
  for candidate in (point - 0.08, point - 0.06, point, point + 0.06, point + 0.08, lower):
    if low <= candidate <= high:
      knots.add(float(candidate))
  ordered = sorted(knots)

  def priceOf(error):
    return 4.0 if error <= 0.06 else (3.0 if error <= 0.08 else 0.0)

  total = 0.0
  # 폭이 0인 조각은 원자로 다룬다 — 구현과 같은 처리다.
  for index in range(len(masses)):
    a, b = float(edges[index]), float(edges[index + 1])
    if b == a and a >= lower:
      total += float(masses[index]) * (a * priceOf(abs(point - a)) / (4.0 * mu) - abs(point - a))

  for start, stop in zip(ordered[:-1], ordered[1:]):
    if stop <= start:
      continue
    middle = 0.5 * (start + stop)
    if middle < lower:
      continue
    density = 0.0
    for index in range(len(masses)):
      a, b = float(edges[index]), float(edges[index + 1])
      if b > a and a <= middle <= b:
        density += float(masses[index]) / (b - a)
    if density == 0.0:
      continue
    price = priceOf(abs(point - middle))
    ends = [value * price / (4.0 * mu) - abs(point - value) for value in (start, stop)]
    total += density * 0.5 * (ends[0] + ends[1]) * (stop - start)
  return total


# --------------------------------------------------------------------------------------
# 분포 복원
# --------------------------------------------------------------------------------------


def testQuantileCurveMassesSumToOne():
  curve = np.linspace(0.1, 0.9, len(ALPHAS))[None, :]
  distribution = quantile_curve_distribution(curve)
  assert distribution.masses.shape == (1, len(ALPHAS) + 1)
  assert distribution.masses.sum() == pytest.approx(1.0)
  # 꼬리는 인접 구간과 같은 폭이고 질량은 각각 alphas[0], 1 - alphas[-1]이다.
  assert distribution.masses[0, 0] == pytest.approx(ALPHAS[0])
  assert distribution.masses[0, -1] == pytest.approx(1.0 - ALPHAS[-1])


def testQuantileCurveClipsSupportAndKeepsMass():
  """지지집합을 `[0, 1]`로 자르면 잘린 조각은 경계 위 원자가 되고 질량은 보존된다."""
  curve = np.linspace(-0.4, 1.4, len(ALPHAS))[None, :]
  distribution = quantile_curve_distribution(curve)
  assert distribution.edges.min() >= 0.0
  assert distribution.edges.max() <= 1.0
  assert np.all(np.diff(distribution.edges, axis=1) >= 0.0)
  assert distribution.masses.sum() == pytest.approx(1.0)


def testMonotoneQuantilesFixesCrossing():
  crossed = np.array([[0.3, 0.2, 0.5, 0.4]])
  assert monotone_quantiles(crossed).tolist() == [[0.3, 0.3, 0.5, 0.5]]


def testLocationScaleUsesOperationalPointAsLocation():
  standard = np.linspace(-2.0, 2.0, len(ALPHAS))
  location = np.array([0.4, 0.7])
  scale = np.array([0.05, 0.20])
  distribution = location_scale_distribution(location, scale, standard)
  # 폭이 큰 행의 분위 범위가 더 넓다.
  spans = distribution.edges[:, -1] - distribution.edges[:, 0]
  assert spans[1] > spans[0]


def testStandardizedQuantilesDropsNonFinite():
  sample = np.array([0.0, 1.0, -1.0, np.nan, np.inf])
  values = standardized_quantiles(sample, alphas=(0.25, 0.75))
  assert np.isfinite(values).all()


# --------------------------------------------------------------------------------------
# 기대 이득 — 계단을 정확히 적분하는가
# --------------------------------------------------------------------------------------


def testExpectedUtilityMatchesNumericIntegration():
  generator = np.random.default_rng(20260809)
  curve = np.sort(generator.uniform(0.05, 0.95, size=(3, len(ALPHAS))), axis=1)
  distribution = quantile_curve_distribution(curve)
  points = np.array([[0.30, 0.50, 0.70]] * 3)
  mu = 0.52

  computed = expected_utility(distribution, points, mu)
  for row in range(3):
    for column in range(3):
      expected = referenceUtility(
        distribution.edges[row], distribution.masses[row], points[row, column], mu
      )
      assert computed[row, column] == pytest.approx(expected, abs=1e-12)


def testExpectedUtilityOnPointMassEqualsRowContribution():
  """폭이 0인 분포에서는 기대값이 설계서 12 2.1절의 `u(p)` 그 자체가 되어야 한다."""
  actual = 0.62
  distribution = RowDistribution(
    edges=np.full((1, 2), actual), masses=np.ones((1, 1))
  )
  mu = 0.5
  points = np.array([[actual, actual + 0.05, actual + 0.07, actual + 0.09]])
  computed = expected_utility(distribution, points, mu)[0]
  for index, price in enumerate([4.0, 4.0, 3.0, 0.0]):
    error = abs(points[0, index] - actual)
    assert computed[index] == pytest.approx(actual * price / (4.0 * mu) - error)


def testExpectedUtilityIgnoresMassBelowScoringFilter():
  """`y < 0.10`인 실현은 두 항 모두에 0을 기여한다 (설계서 12 2.2절)."""
  belowOnly = RowDistribution(edges=np.array([[0.0, 0.05]]), masses=np.ones((1, 1)))
  points = np.array([[0.02, 0.30]])
  assert expected_utility(belowOnly, points, 0.5) == pytest.approx(np.zeros((1, 2)))


def testExpectedUtilityRejectsBadShapes():
  distribution = quantile_curve_distribution(np.linspace(0.1, 0.9, len(ALPHAS))[None, :])
  with pytest.raises(ValueError):
    expected_utility(distribution, np.zeros((2, 3)), 0.5)
  with pytest.raises(ValueError):
    expected_utility(distribution, np.zeros((1, 3)), 0.0)


# --------------------------------------------------------------------------------------
# 결정 — 행 간 연산이 없다
# --------------------------------------------------------------------------------------


def makeDistribution(rows, seed=11):
  generator = np.random.default_rng(seed)
  location = generator.uniform(0.15, 0.85, size=rows)
  scale = generator.uniform(0.02, 0.25, size=rows)
  standard = np.quantile(generator.standard_normal(5000), np.asarray(ALPHAS))
  return location_scale_distribution(location, scale, standard), location


def testOptimalShiftIsChunkInvariant():
  distribution, anchor = makeDistribution(300)
  small = optimal_shift(distribution, anchor, 0.5, chunk=17)
  large = optimal_shift(distribution, anchor, 0.5, chunk=4096)
  assert np.array_equal(small, large)


def testOptimalShiftStaysInsideGrid():
  distribution, anchor = makeDistribution(200)
  shift = optimal_shift(distribution, anchor, 0.5)
  assert shift.min() >= DECISION_GRID.min()
  assert shift.max() <= DECISION_GRID.max()
  assert np.isin(shift, DECISION_GRID).all()


def testDecisionGridIsTheNarrowBiasGrid():
  """설계서 07 9절이 고정한 `narrow` 격자를 그대로 쓴다 — 여기서 넓히지 않는다."""
  assert DECISION_GRID is BIAS_GRID


def testTieBreakPrefersSmallerShift():
  """평평한 이득에서는 덜 움직이는 쪽을 고른다 (`calibration._argbest`와 같은 규칙)."""
  # 지지집합이 채점 하한 아래에만 있으면 모든 격자점의 이득이 0으로 같다.
  distribution = RowDistribution(edges=np.array([[0.0, 0.05]]), masses=np.ones((1, 1)))
  assert optimal_shift(distribution, np.array([0.02]), 0.5) == pytest.approx(np.zeros(1))


def testDecideClipsToUnitInterval():
  distribution = RowDistribution(edges=np.array([[0.97, 0.99]]), masses=np.ones((1, 1)))
  point, shift = decide(distribution, np.array([0.99]), 0.5)
  assert 0.0 <= float(point[0]) <= 1.0
  assert float(shift[0]) in set(DECISION_GRID.tolist())


def testDecidePicksPointNearMassWhenSpreadIsTight():
  """폭이 좁으면 결정점이 질량 위로 간다 — 규칙이 실제로 계단을 겨냥한다는 최소 확인."""
  standard = np.quantile(np.random.default_rng(3).standard_normal(20_000), np.asarray(ALPHAS))
  distribution = location_scale_distribution(np.array([0.50]), np.array([0.01]), standard)
  point, _ = decide(distribution, np.array([0.50]), 0.5)
  assert abs(float(point[0]) - 0.50) <= 0.06


def testEmptyAnchorReturnsEmpty():
  distribution = RowDistribution(edges=np.zeros((0, 2)), masses=np.zeros((0, 1)))
  assert optimal_shift(distribution, np.empty(0), 0.5).size == 0


# --------------------------------------------------------------------------------------
# 밴드 이동 — 조건 E가 걸리는 쌍
# --------------------------------------------------------------------------------------


def makeTerms(seed=5, rows=400):
  generator = np.random.default_rng(seed)
  terms = {}
  for column in TARGET_COLS:
    actual = generator.uniform(EVALUATION_RATIO, 1.0, size=rows)
    predicted = np.clip(actual + generator.normal(0.0, 0.08, size=rows), 0.0, 1.0)
    terms[column] = (predicted, actual)
  return terms


def testBandTransitionBetweenMatchesCalibrationPathOnSamePair():
  """`(무보정 → 보정)` 쌍에서는 `calibration.band_transition()`과 같은 표가 나와야 한다."""
  terms = makeTerms()
  calibration = fit_bias_metric(terms)
  shifted = {
    column: (calibration(predicted), actual) for column, (predicted, actual) in terms.items()
  }
  expected = band_transition(terms, calibration)
  computed = band_transition_between(terms, shifted)
  pd.testing.assert_frame_equal(computed, expected)


def testBandTransitionBetweenCountsZeroForIdenticalPredictions():
  terms = makeTerms(seed=6)
  frame = band_transition_between(terms, terms)
  assert int(frame.loc["합계", "밴드 이동"]) == 0
  assert int(frame.loc["합계", "순증"]) == 0


def testBandTransitionBetweenRejectsMisalignedRows():
  terms = makeTerms(seed=7)
  other = {column: (predicted, actual[::-1]) for column, (predicted, actual) in terms.items()}
  with pytest.raises(ValueError, match="행 정렬"):
    band_transition_between(terms, other)


# --------------------------------------------------------------------------------------
# 채점행 정렬
# --------------------------------------------------------------------------------------


def testScoredRowsMatchesNormalizedTerms():
  labels = makeLabels()
  labels.loc[labels.index[:10], TARGET_COLS[0]] = 0.0  # 비채점 행을 만든다
  predictions = pd.DataFrame(
    {column: np.linspace(0.0, CAPACITY_KWH[column], len(labels)) for column in TARGET_COLS},
    index=labels.index,
  )
  terms = normalized_terms(labels, predictions, labels.index, TARGET_COLS)
  for column in TARGET_COLS:
    mask = scored_rows(labels, labels.index, column)
    expected = labels.loc[labels.index, column].to_numpy(dtype=float)[mask]
    assert np.array_equal(terms[column][1] * CAPACITY_KWH[column], expected)


def testScoredMeanActualUsesScoredRowsOnly():
  labels = makeLabels()
  labels[TARGET_COLS[0]] = CAPACITY_KWH[TARGET_COLS[0]] * np.where(
    np.arange(len(labels)) % 2 == 0, 0.05, 0.80
  )
  means = scored_mean_actual(labels, labels.index, TARGET_COLS)
  assert means[TARGET_COLS[0]] == pytest.approx(0.80)


# --------------------------------------------------------------------------------------
# 학습 배관 — `run_window_pooled()`과 같은 계산인가
# --------------------------------------------------------------------------------------


def testWindowDesignReproducesRunWindowPooledBitForBit(pooledEnv):
  """조립을 떼어 낸 경로가 통합 경로와 **절대차 0.0**이어야 한다 (설계서 12 4.3절)."""
  labels = makeLabels()
  config = get_feature_set("official_mean")
  predictEnd = pooledEnv["predictEnd"]

  reference = run_window_pooled(
    config,
    TINY_WINDOW,
    PREDICT_START,
    predictEnd,
    labels=labels,
    ldaps=pooledEnv["ldaps"],
    gfs=pooledEnv["gfs"],
    turbine_locations=pooledEnv["turbines"],
    make_estimator=makeTree,
  )

  design = build_window_design(
    config,
    TINY_WINDOW,
    TRAIN_WINDOWS[TINY_WINDOW],
    (PREDICT_START, predictEnd),
    labels=labels,
    ldaps=pooledEnv["ldaps"],
    gfs=pooledEnv["gfs"],
    turbine_locations=pooledEnv["turbines"],
  )
  trainIndex = design.train_frame.index
  values = stacked_values(labels, TARGET_COLS, index=trainIndex, scale=CAPACITY_KWH)
  model = fit_pooled_values(design, values, make_estimator=makeTree)
  computed = predict_capacity(design, model, design.predict_frame.index)

  assert list(computed.columns) == list(reference.predictions.columns)
  assert list(computed.index) == list(reference.predictions.index)
  difference = computed.to_numpy() - reference.predictions.to_numpy()
  assert np.abs(difference).max() == 0.0


def testWindowDesignRejectsUnknownSourceAndMissingRows(pooledEnv):
  labels = makeLabels()
  design = build_window_design(
    get_feature_set("official_mean"),
    TINY_WINDOW,
    TRAIN_WINDOWS[TINY_WINDOW],
    (PREDICT_START, pooledEnv["predictEnd"]),
    labels=labels,
    ldaps=pooledEnv["ldaps"],
    gfs=pooledEnv["gfs"],
    turbine_locations=pooledEnv["turbines"],
  )
  with pytest.raises(ValueError, match="source"):
    design.matrix("valid")
  with pytest.raises(ValueError, match="없는 행"):
    design.design(pd.Index([10_000]), TARGET_COLS, source="predict")


def testFitPooledValuesAcceptsArbitraryTargetAndDropsNaN(pooledEnv):
  """잔차 규모 모델이 쓰는 경로 — 라벨이 아닌 값으로 학습하고 NaN 행을 떨어뜨린다."""
  labels = makeLabels()
  design = build_window_design(
    get_feature_set("official_mean"),
    TINY_WINDOW,
    TRAIN_WINDOWS[TINY_WINDOW],
    (PREDICT_START, pooledEnv["predictEnd"]),
    labels=labels,
    ldaps=pooledEnv["ldaps"],
    gfs=pooledEnv["gfs"],
    turbine_locations=pooledEnv["turbines"],
  )
  trainIndex = design.train_frame.index
  magnitude = pd.DataFrame(
    {column: np.abs(np.sin(np.arange(len(trainIndex)))) for column in TARGET_COLS},
    index=trainIndex,
  )
  magnitude.iloc[:5, 0] = np.nan
  values = stacked_values(magnitude, TARGET_COLS)
  model = fit_pooled_values(design, values, make_estimator=lambda: DecisionTreeRegressor(
    max_depth=3, random_state=0
  ))
  predicted = predict_capacity(design, model, design.predict_frame.index)
  assert predicted.notna().all().all()
  assert (predicted >= 0).all().all()


def testStackedValuesScalesByCapacity():
  labels = makeLabels()
  values = stacked_values(labels, TARGET_COLS, scale=CAPACITY_KWH)
  for column in TARGET_COLS:
    assert values.loc[column].max() <= 1.0
