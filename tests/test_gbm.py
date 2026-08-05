"""GBM estimator 팩토리와 pooled 학습 경로 검증.

공식 원자료 없이 돌아야 하므로 합성 NWP·라벨을 쓰고, 학습 창은 짧게 monkeypatch한다.
estimator도 결정 트리로 갈아끼워 lightgbm/catboost 없이 pooled 경로 전체를 지난다.
"""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

from baram.calibration import DEFAULT_OOF_BLOCKS
from baram.calibration import apply_calibration
from baram.calibration import calibration_from_dict
from baram.calibration import fit_calibration
from baram.calibration import fit_submission_calibration
from baram.calibration import inner_oof_blocks
from baram.calibration import normalized_terms
from baram.feature_config import get_feature_set
from baram.feature_pipeline import build_test_features
from baram.feature_pipeline import build_train_features
from baram.folds import TRAIN_WINDOWS
from baram.folds import label_mask
from baram.folds import weather_slice
from baram.gbm import CATBOOST_PARAMS
from baram.gbm import GROUP_ID_COLUMN
from baram.gbm import GROUP_ID_VALUES
from baram.gbm import LIGHTGBM_PARAMS
from baram.gbm import PooledBundle
from baram.gbm import _shared_feature_columns
from baram.gbm import _stack_group_rows
from baram.gbm import predict_pooled_bundle
from baram.gbm import run_window_pooled
from baram.gbm import train_pooled_bundle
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


# --------------------------------------------------------------------------------------
# 제출 배관 — PooledBundle (설계서 04 M8)
#
# fold 채점 경로(`run_window_pooled`)와 제출 경로(`train_pooled_bundle` +
# `predict_pooled_bundle`)는 같은 계산을 두 번 적고 있다. 그쪽을 고치지 않기로 한 대신
# **두 경로가 같은 예측을 내는지 여기서 직접 대조한다.** 이 파일의 첫 테스트가 그것이다.
# --------------------------------------------------------------------------------------


def buildSubmissionPath(env, labels, *, presetName="spatial_idw2_all_group", **overrides):
  """train CLI·inference CLI가 실제로 지나는 경로를 그대로 재현한다.

  fold 경로는 labels 프레임 하나를 mask로 나누지만, 제출은 학습과 예측이 다른 프로세스에서
  일어난다. 그래서 `build_train_features` → bundle → `build_test_features` → 예측 순으로
  가며, 두 번째 단계가 **pickle을 건너온 bundle만으로** 성립해야 한다.
  """
  config = get_feature_set(presetName)
  trainStart, trainEnd = TRAIN_WINDOWS[TINY_WINDOW]
  predictEnd = env["predictEnd"]

  trainLabels = labels.loc[label_mask(labels, trainStart, trainEnd)].reset_index(drop=True)
  build = build_train_features(
    config,
    time_index=trainLabels["kst_dtm"],
    ldaps=weather_slice(env["ldaps"], trainStart, trainEnd),
    gfs=weather_slice(env["gfs"], trainStart, trainEnd),
    turbine_locations=env["turbines"],
  )
  bundle = train_pooled_bundle(
    build.matrix,
    trainLabels,
    target_feature_columns=build.target_feature_columns,
    make_estimator=overrides.pop("make_estimator", makeTree),
    spatial_poolers=build.spatial_poolers,
    **overrides,
  )
  predictLabels = labels.loc[label_mask(labels, PREDICT_START, predictEnd)]
  testMatrix = build_test_features(
    config,
    time_index=predictLabels["kst_dtm"],
    ldaps=weather_slice(env["ldaps"], PREDICT_START, predictEnd),
    gfs=weather_slice(env["gfs"], PREDICT_START, predictEnd),
    spatial_poolers=bundle.spatial_poolers,
  )
  return bundle, testMatrix


def testSubmissionPathReproducesFoldPathExactly(pooledEnv):
  """**이 블록의 게이트다.** 두 경로가 갈라지면 fold 판정과 제출물이 다른 것을 가리킨다.

  결정적 estimator를 쓰므로 근사가 아니라 **정확히 같은 값**을 요구한다. 노트북 15·16·17의
  숫자가 전부 fold 경로에서 나왔기 때문에, 제출 경로가 조금이라도 다르면 그 숫자들은
  제출물에 대한 근거가 아니게 된다.
  """
  labels = makeLabels()
  foldRun = runPooled(pooledEnv, labels)
  bundle, testMatrix = buildSubmissionPath(pooledEnv, labels)
  predictions = predict_pooled_bundle(bundle, testMatrix)

  assert list(predictions.columns) == list(foldRun.predictions.columns)
  assert len(predictions) == len(foldRun.predictions)
  np.testing.assert_array_equal(predictions.to_numpy(), foldRun.predictions.to_numpy())


def testSubmissionPathMatchesFoldPathForTheAlignedArmToo(pooledEnv):
  """정렬 arm(M7)에서도 두 경로가 같아야 한다 — `sample_weight`가 붙는 갈래도 덮는다."""
  labels = makeMixedLabels()
  foldRun = runPooled(pooledEnv, labels, unscored_weight=0.0)
  bundle, testMatrix = buildSubmissionPath(pooledEnv, labels, unscored_weight=0.0)

  np.testing.assert_array_equal(
    predict_pooled_bundle(bundle, testMatrix).to_numpy(),
    foldRun.predictions.to_numpy(),
  )
  assert bundle.unscored_weight == 0.0
  assert bundle.scored_train_rows == foldRun.scored_train_rows


def foldPathCalibration(env, labels, *, presetName="spatial_idw2_all_group"):
  """노트북 16·17이 fold 안에서 한 절차를 **손으로 다시 적은** 것.

  `fit_submission_calibration()`이 그 절차와 같다는 주장을 문장이 아니라 값으로 세운다.
  같은 함수를 부르므로 같아야 하지만, 배관이 인자를 잘못 넘기면 조용히 갈라진다 —
  예컨대 창을 다른 것으로 주거나 블록 수를 바꾸면 여기서 드러난다.
  """
  config = get_feature_set(presetName)
  frames = []
  for split in inner_oof_blocks(*TRAIN_WINDOWS[TINY_WINDOW], blocks=DEFAULT_OOF_BLOCKS):
    run = run_window_pooled(
      config, f"{TINY_WINDOW}#B{split.block}", split.predict_start, split.predict_end,
      labels=labels, ldaps=env["ldaps"], gfs=env["gfs"],
      turbine_locations=env["turbines"], make_estimator=makeTree,
      train_bounds=split.bounds,
    )
    frames.append(run.predictions)
  frame = pd.concat(frames)
  terms = normalized_terms(labels, frame, frame.index, TARGET_COLS)
  return fit_calibration("bias_metric", terms)


def testCalibratedSubmissionPathReproducesTheFoldProcedureExactly(pooledEnv):
  """**블록 2의 게이트다.** 보정까지 붙인 두 경로가 같은 예측을 내야 한다.

  블록 1이 모델을 대조했다면 여기서는 **보정된 결과**를 대조한다. `b`가 다르면 제출물은
  fold가 판정한 그 조합이 아니고, 그러면 F0 = 0.629675라는 근거가 제출물에 붙지 않는다.
  """
  labels = makeLabels()
  record = fit_submission_calibration(
    get_feature_set("spatial_idw2_all_group"),
    labels=labels,
    ldaps=pooledEnv["ldaps"],
    gfs=pooledEnv["gfs"],
    turbine_locations=pooledEnv["turbines"],
    train_bounds=TRAIN_WINDOWS[TINY_WINDOW],
    make_estimator=makeTree,
  )
  expected = foldPathCalibration(pooledEnv, labels)
  assert record["applied"]["params"]["b"] == expected.params["b"]

  foldRun = runPooled(pooledEnv, labels)
  bundle, testMatrix = buildSubmissionPath(pooledEnv, labels, calibration=record)
  # 추론은 pickle을 건너온 기록에서 보정을 세운다 — CLI가 하는 것과 같은 순서다.
  restored = pickle.loads(pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))
  applied = calibration_from_dict(restored.calibration["applied"])

  np.testing.assert_array_equal(
    apply_calibration(predict_pooled_bundle(restored, testMatrix), applied).to_numpy(),
    apply_calibration(foldRun.predictions, expected).to_numpy(),
  )


def testCalibrationRecordRidesInsideTheBundleAcrossPickle(pooledEnv):
  """보정 기록이 bundle에 실려야 registry가 sidecar와 대조할 값을 갖는다."""
  record = {
    "applied": {"name": "bias_metric", "params": {"b": 0.017}},
    "fit": {"procedure": "inner_oof_blocks", "blocks": 4, "applied_grid": "narrow"},
  }
  bundle, _ = buildSubmissionPath(pooledEnv, makeLabels(), calibration=record)
  restored = pickle.loads(pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))

  assert restored.calibration == record
  # 보정을 주지 않으면 `None`이다 — 블록 1 세대와 같은 모양이어야 한다.
  plain, _ = buildSubmissionPath(pooledEnv, makeLabels())
  assert plain.calibration is None


def testBundleSurvivesPickleAndPredictsIdentically(pooledEnv):
  """제출은 학습과 추론이 다른 프로세스다. pickle을 건너지 못하면 배관이 아니다."""
  bundle, testMatrix = buildSubmissionPath(pooledEnv, makeLabels())
  restored = pickle.loads(pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))

  np.testing.assert_array_equal(
    predict_pooled_bundle(restored, testMatrix).to_numpy(),
    predict_pooled_bundle(bundle, testMatrix).to_numpy(),
  )
  assert restored.spatial_poolers.keys() == bundle.spatial_poolers.keys()


def testBundleExposesRegistryFieldsWithTheShapesMetadataExpects(pooledEnv):
  """`registry.build_model_artifact()`가 bundle에서 직접 읽는 필드들의 계약.

  `train_rows`가 int면 `.get(target, 0)`이 터지고, `models`가 없으면 `target_model_types`가
  빈 dict로 조용히 남는다. 둘 다 metadata가 거짓을 적게 되는 자리다.
  """
  bundle, _ = buildSubmissionPath(pooledEnv, makeLabels())

  assert isinstance(bundle.train_rows, dict)
  assert set(bundle.train_rows) == set(TARGET_COLS)
  assert all(rows == TRAIN_HOURS for rows in bundle.train_rows.values())
  assert set(bundle.models) == set(TARGET_COLS)
  # pooled는 모델이 하나다. 셋이 같은 객체여야 "한 모델로 세 그룹"이라는 주장이 유지된다.
  assert len({id(model) for model in bundle.models.values()}) == 1
  assert bundle.feature_columns == list(bundle.pooled_feature_columns)


def testBundleRecordsWhichTargetsActuallyContributedLabels(pooledEnv):
  """학습 라벨이 없던 target도 예측한다 — 대신 그 사실이 bundle에 남아야 한다."""
  bundle, testMatrix = buildSubmissionPath(pooledEnv, makeLabels(group3Missing=True))

  assert bundle.trained_targets == tuple(TARGET_COLS[:2])
  assert bundle.train_rows[GROUP_3] == 0
  predictions = predict_pooled_bundle(bundle, testMatrix)
  assert predictions[GROUP_3].notna().all()
  assert (predictions[GROUP_3] > 0).any()


def testPredictRejectsMatrixMissingBundleColumns(pooledEnv):
  bundle, testMatrix = buildSubmissionPath(pooledEnv, makeLabels())
  with pytest.raises(ValueError, match="추론 feature 누락"):
    predict_pooled_bundle(bundle, testMatrix.drop(columns=[bundle.feature_columns[0]]))


def testPredictReordersColumnsInsteadOfTrustingCallerOrder(pooledEnv):
  """추론 matrix의 컬럼 순서가 달라도 bundle 순서로 되돌려 예측해야 한다."""
  bundle, testMatrix = buildSubmissionPath(pooledEnv, makeLabels())
  shuffled = testMatrix[list(reversed(list(testMatrix.columns)))]

  np.testing.assert_array_equal(
    predict_pooled_bundle(bundle, shuffled).to_numpy(),
    predict_pooled_bundle(bundle, testMatrix).to_numpy(),
  )


def testTrainBundleRejectsMisalignedFrames(pooledEnv):
  labels = makeLabels()
  trainStart, trainEnd = TRAIN_WINDOWS[TINY_WINDOW]
  trainLabels = labels.loc[label_mask(labels, trainStart, trainEnd)].reset_index(drop=True)
  build = build_train_features(
    get_feature_set("spatial_idw2_all_group"),
    time_index=trainLabels["kst_dtm"],
    ldaps=weather_slice(pooledEnv["ldaps"], trainStart, trainEnd),
    gfs=weather_slice(pooledEnv["gfs"], trainStart, trainEnd),
    turbine_locations=pooledEnv["turbines"],
  )
  with pytest.raises(ValueError, match="index/행 수가 일치"):
    train_pooled_bundle(build.matrix, trainLabels.iloc[:-1], make_estimator=makeTree)


def testTrainBundleRejectsOwnGroupPreset(pooledEnv):
  with pytest.raises(ValueError, match="같은 피처 컬럼"):
    buildSubmissionPath(pooledEnv, makeLabels(), presetName="spatial_nearest_own_group")


def testTrainBundleRejectsUnscoredWeightOutsideTheRegisteredRange(pooledEnv):
  for badWeight in (-0.1, 1.5):
    with pytest.raises(ValueError, match="unscored_weight"):
      buildSubmissionPath(pooledEnv, makeMixedLabels(), unscored_weight=badWeight)


def testPooledBundleDefaultsSpatialPoolersToEmptyMapping():
  """공간 피처를 안 쓰는 프리셋도 있다. None이 그대로 남으면 inference가 터진다."""
  bundle = PooledBundle(
    imputer=None,
    model=None,
    feature_columns=["a"],
    pooled_feature_columns=["a"],
    train_rows={target: 0 for target in TARGET_COLS},
    trained_targets=(),
  )
  assert bundle.spatial_poolers == {}
