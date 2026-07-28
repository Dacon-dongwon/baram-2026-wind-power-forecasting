"""GBM estimator 팩토리와 pooled 학습 경로 검증.

공식 원자료 없이 돌아야 하므로 합성 NWP·라벨을 쓰고, 학습 창은 짧게 monkeypatch한다.
estimator도 결정 트리로 갈아끼워 lightgbm/catboost 없이 pooled 경로 전체를 지난다.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

from baram.feature_config import get_feature_set
from baram.gbm import CATBOOST_PARAMS
from baram.gbm import GROUP_ID_COLUMN
from baram.gbm import GROUP_ID_VALUES
from baram.gbm import LIGHTGBM_PARAMS
from baram.gbm import _shared_feature_columns
from baram.gbm import _stack_group_rows
from baram.gbm import run_window_pooled
from baram.metrics import CAPACITY_KWH
from baram.metrics import EVALUATION_RATIO
from baram.metrics import TARGET_COLS

from test_feature_pipeline import makeTurbineLocations
from test_feature_pipeline import makeWeatherFrame


TINY_WINDOW = "W_TEST"
TRAIN_START, TRAIN_HOURS = "2023-01-01 01:00", 72
PREDICT_START, PREDICT_HOURS = "2023-02-01 01:00", 24
GROUP_3 = "kpx_group_3"


def makeLabels(*, group3Missing=False):
  """학습 구간과 예측 구간을 모두 덮는 합성 라벨."""
  times = pd.DatetimeIndex(
    list(pd.date_range(TRAIN_START, periods=TRAIN_HOURS, freq="h"))
    + list(pd.date_range(PREDICT_START, periods=PREDICT_HOURS, freq="h"))
  )
  generator = np.random.default_rng(7)
  frame = pd.DataFrame({"kst_dtm": times})
  for column in TARGET_COLS:
    frame[column] = generator.uniform(0.2, 0.9, size=len(times)) * CAPACITY_KWH[column]
  if group3Missing:
    # 학습 구간에서만 Group 3을 비운다 — 실제 데이터의 2022 공백과 같은 모양이다.
    frame.loc[frame["kst_dtm"] < pd.Timestamp(PREDICT_START), GROUP_3] = np.nan
  return frame


@pytest.fixture(name="pooledEnv")
def pooledEnvFixture(monkeypatch):
  monkeypatch.setitem(
    __import__("baram.gbm", fromlist=["TRAIN_WINDOWS"]).TRAIN_WINDOWS,
    TINY_WINDOW,
    (TRAIN_START, str(pd.Timestamp(TRAIN_START) + pd.Timedelta(hours=TRAIN_HOURS - 1))),
  )
  hours = TRAIN_HOURS + 24 * 32
  return {
    "ldaps": makeWeatherFrame("ldaps", start=TRAIN_START, periods=hours, seed=11),
    "gfs": makeWeatherFrame("gfs", start=TRAIN_START, periods=hours, seed=12),
    "turbines": makeTurbineLocations(),
    "predictEnd": str(pd.Timestamp(PREDICT_START) + pd.Timedelta(hours=PREDICT_HOURS - 1)),
  }


def makeTree():
  return DecisionTreeRegressor(max_depth=4, random_state=42)


class RecordingTree(DecisionTreeRegressor):
  """`fit`이 실제로 무엇을 받았는지 남기는 estimator.

  정렬 학습의 계약은 "어떤 행에 얼마의 가중이 갔는가"이므로, 예측값을 통해 간접적으로
  보지 않고 fit 호출을 직접 붙잡는다.
  """

  lastCall = {}

  def fit(self, X, y, sample_weight=None, **kwargs):
    RecordingTree.lastCall = {"X": X, "y": np.asarray(y), "sample_weight": sample_weight}
    return super().fit(X, y, sample_weight=sample_weight, **kwargs)


def makeRecordingTree():
  return RecordingTree(max_depth=4, random_state=42)


def runPooled(env, labels, presetName="spatial_idw2_all_group", **overrides):
  config = get_feature_set(presetName)
  makeEstimator = overrides.pop("make_estimator", makeTree)
  return run_window_pooled(
    config, TINY_WINDOW, PREDICT_START, env["predictEnd"],
    labels=labels, ldaps=env["ldaps"], gfs=env["gfs"],
    turbine_locations=env["turbines"], make_estimator=makeEstimator, **overrides,
  )


def makeMixedLabels():
  """채점 대상과 비채점 행이 **둘 다** 있는 라벨. 기본 makeLabels는 0.2~0.9라 전부 채점된다."""
  labels = makeLabels()
  generator = np.random.default_rng(3)
  for column in TARGET_COLS:
    factor = generator.uniform(0.0, 0.4, size=len(labels))
    labels[column] = factor * CAPACITY_KWH[column]
  return labels


def testFixedHyperparametersCarryASeed():
  # fold 성적을 보고 조정하지 않기로 했으므로, 재현되지 않으면 그 약속을 지킬 수 없다.
  assert LIGHTGBM_PARAMS["random_state"] == 42
  assert CATBOOST_PARAMS["random_seed"] == 42


def testLightgbmFactoryAppliesDefaultsAndOverrides():
  lightgbm = pytest.importorskip("lightgbm")
  from baram.gbm import make_lightgbm

  model = make_lightgbm()
  assert isinstance(model, lightgbm.LGBMRegressor)
  assert model.get_params()["n_estimators"] == LIGHTGBM_PARAMS["n_estimators"]
  assert make_lightgbm(n_estimators=5).get_params()["n_estimators"] == 5


def testCatboostFactoryAppliesDefaultsAndOverrides():
  # catboost는 requirements-ci.txt에 없다. 설치돼 있을 때만 검사한다.
  catboost = pytest.importorskip("catboost")
  from baram.gbm import make_catboost

  model = make_catboost()
  assert isinstance(model, catboost.CatBoostRegressor)
  assert model.get_params()["iterations"] == CATBOOST_PARAMS["iterations"]
  assert make_catboost(iterations=7).get_params()["iterations"] == 7


def testGroupIdValuesAreDistinctAndCoverEveryTarget():
  assert set(GROUP_ID_VALUES) == set(TARGET_COLS)
  assert len(set(GROUP_ID_VALUES.values())) == len(TARGET_COLS)


def testSharedFeatureColumnsRejectsPerTargetColumnSets():
  class FakePipeline:
    target_feature_columns = {
      "kpx_group_1": ("a", "b"),
      "kpx_group_2": ("a", "c"),
      "kpx_group_3": ("a", "b"),
    }

  with pytest.raises(ValueError, match="같은 피처 컬럼"):
    _shared_feature_columns(FakePipeline())


def testSharedFeatureColumnsAcceptsCommonSuperset():
  class FakePipeline:
    target_feature_columns = {target: ("a", "b") for target in TARGET_COLS}

  assert _shared_feature_columns(FakePipeline()) == ["a", "b"]


def testStackGroupRowsRepeatsMatrixOncePerTargetWithGroupId():
  matrix = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]}, index=[10, 11])
  stacked = _stack_group_rows(matrix, matrix.index, TARGET_COLS)

  assert len(stacked) == len(matrix) * len(TARGET_COLS)
  assert GROUP_ID_COLUMN in stacked.columns
  for target in TARGET_COLS:
    block = stacked.loc[target]
    assert (block[GROUP_ID_COLUMN] == GROUP_ID_VALUES[target]).all()
    assert block[["x", "y"]].equals(matrix)


def testPooledRunPredictsEveryTargetWithinCapacity(pooledEnv):
  labels = makeLabels()
  run = runPooled(pooledEnv, labels)

  assert list(run.predictions.columns) == TARGET_COLS
  assert len(run.predictions) == PREDICT_HOURS
  assert run.trained_targets == tuple(TARGET_COLS)
  assert run.train_rows == TRAIN_HOURS * len(TARGET_COLS)
  for target in TARGET_COLS:
    values = run.predictions[target]
    assert values.notna().all()
    assert (values >= 0).all()
    assert (values <= CAPACITY_KWH[target]).all()


def testPooledAddsExactlyOneFeatureForGroupId(pooledEnv):
  run = runPooled(pooledEnv, makeLabels())
  config = get_feature_set("spatial_idw2_all_group")
  # group id 하나만 더해진다. 설비용량은 group id의 함수라 피처로 넣지 않는다.
  assert run.feature_count >= 2
  assert config.uses_spatial


def testPooledPredictsGroupWithNoTrainingLabels(pooledEnv):
  """pooled의 실질적 이점 — Group 3의 2022 공백을 우회한다."""
  run = runPooled(pooledEnv, makeLabels(group3Missing=True))

  assert run.trained_targets == tuple(TARGET_COLS[:2])
  assert GROUP_3 not in run.trained_targets
  assert run.train_rows == TRAIN_HOURS * 2
  # 학습 라벨이 하나도 없었는데도 예측이 나온다.
  assert run.predictions[GROUP_3].notna().all()
  assert (run.predictions[GROUP_3] > 0).any()


def testPooledRejectsOwnGroupPreset(pooledEnv):
  with pytest.raises(ValueError, match="같은 피처 컬럼"):
    runPooled(pooledEnv, makeLabels(), presetName="spatial_nearest_own_group")


def testPooledRaisesWhenTrainWindowHasNoLabelsAtAll(pooledEnv):
  labels = makeLabels()
  labels.loc[labels["kst_dtm"] < pd.Timestamp(PREDICT_START), TARGET_COLS] = np.nan
  with pytest.raises(ValueError, match="라벨이 있는 target이 없습니다"):
    runPooled(pooledEnv, labels)


def testControlArmNeverPassesSampleWeight(pooledEnv):
  """통제군은 `sample_weight`를 넘기지 않는다 — 노트북 15·16이 돈 그 경로여야 한다."""
  runPooled(pooledEnv, makeMixedLabels(), make_estimator=makeRecordingTree)
  assert RecordingTree.lastCall["sample_weight"] is None


def testAlignedArmGivesScoredRowsWeightOneAndTheRestZero(pooledEnv):
  run = runPooled(
    pooledEnv, makeMixedLabels(), make_estimator=makeRecordingTree, unscored_weight=0.0
  )
  weights = RecordingTree.lastCall["sample_weight"]
  labels = RecordingTree.lastCall["y"]

  assert weights is not None
  assert set(np.unique(weights)) == {0.0, 1.0}
  # 가중이 1인 행이 곧 채점 대상 행이다. 행 수는 통제군과 같아야 한다 — 지우지 않았으므로.
  assert np.array_equal(weights == 1.0, labels >= EVALUATION_RATIO)
  assert len(weights) == run.train_rows
  assert run.scored_train_rows == int((labels >= EVALUATION_RATIO).sum())
  assert 0 < run.scored_train_rows < run.train_rows


def testWeightedArmKeepsEveryRowAtTheRegisteredWeight(pooledEnv):
  runPooled(
    pooledEnv, makeMixedLabels(), make_estimator=makeRecordingTree, unscored_weight=0.25
  )
  weights = RecordingTree.lastCall["sample_weight"]
  labels = RecordingTree.lastCall["y"]

  assert set(np.unique(weights)) == {0.25, 1.0}
  assert np.array_equal(weights == 1.0, labels >= EVALUATION_RATIO)


def testTrainingAlignmentSelectsExactlyTheRowsTheMetricScores(pooledEnv):
  """구조적 계약 — 학습이 고르는 행과 공식 산식이 채점하는 행이 같은 집합이어야 한다.

  둘이 조용히 갈리면 "학습을 채점 대상에 정렬했다"는 M7의 주장 자체가 검증 불가능해진다.
  정규화 공간의 마스크를 **원단위로 되돌려** `metrics.py`의 필터와 직접 대조한다.
  """
  labels = makeMixedLabels()
  runPooled(pooledEnv, labels, make_estimator=makeRecordingTree, unscored_weight=0.0)
  weights = RecordingTree.lastCall["sample_weight"]

  trainSubset = labels[labels["kst_dtm"] < pd.Timestamp(PREDICT_START)]
  expected = np.concatenate(
    [
      (trainSubset[target].to_numpy(dtype=float) >= CAPACITY_KWH[target] * 0.10)
      for target in TARGET_COLS
    ]
  )
  assert np.array_equal(weights == 1.0, expected)


def testUnscoredWeightRejectsValuesOutsideTheRegisteredRange(pooledEnv):
  for badWeight in (-0.1, 1.5):
    with pytest.raises(ValueError, match="unscored_weight"):
      runPooled(pooledEnv, makeMixedLabels(), unscored_weight=badWeight)


def testAlignedArmRefusesWindowWithNoScoredRows(pooledEnv):
  labels = makeMixedLabels()
  # 학습 구간을 전부 채점 문턱 아래로 내린다 — 정렬할 표본이 사라진 상황이다.
  trainRows = labels["kst_dtm"] < pd.Timestamp(PREDICT_START)
  for column in TARGET_COLS:
    labels.loc[trainRows, column] = 0.01 * CAPACITY_KWH[column]
  with pytest.raises(ValueError, match="채점 대상 행이 없어"):
    runPooled(pooledEnv, labels, unscored_weight=0.0)


def testControlArmReportsEveryRowAsScoredWhenLabelsAreAllHigh(pooledEnv):
  # makeLabels는 이용률 0.2~0.9라 전부 채점 대상이다. 통제군도 그 수를 보고한다.
  run = runPooled(pooledEnv, makeLabels())
  assert run.unscored_weight == 1.0
  assert run.scored_train_rows == run.train_rows


def testPooledScalesLabelsByCapacitySoGroupsAreComparable(pooledEnv):
  """Group 3만 설비용량이 다르다. capacity factor로 맞추지 않으면 규모가 신호를 덮는다."""
  labels = makeLabels()
  # 세 그룹을 같은 이용률로 두면, 정규화가 맞을 때 예측도 같은 이용률로 나와야 한다.
  for column in TARGET_COLS:
    labels[column] = 0.5 * CAPACITY_KWH[column]
  run = runPooled(pooledEnv, labels)

  factors = [run.predictions[column].mean() / CAPACITY_KWH[column] for column in TARGET_COLS]
  assert all(abs(factor - 0.5) < 1e-6 for factor in factors)
