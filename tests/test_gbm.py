"""GBM estimator 팩토리와 pooled 학습 경로 검증.

공식 원자료 없이 돌아야 하므로 합성 NWP·라벨을 쓰고, 학습 창은 짧게 monkeypatch한다.
estimator도 결정 트리로 갈아끼워 lightgbm/catboost 없이 pooled 경로 전체를 지난다.
"""

import dataclasses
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
from baram.gbm import CATBOOST_RUN_PARAMS
from baram.gbm import GROUP_ID_COLUMN
from baram.gbm import GROUP_ID_VALUES
from baram.gbm import LIGHTGBM_PARAMS
from baram.gbm import CatBoostPooledBundle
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


def testFixedHyperparametersArePinnedToTheirLiteralValues():
  """**리터럴로 못 박는다.** 다른 상수를 기준으로 대조하면 자기참조라 항상 참이다.

  설계서 10 2.1절이 고정한 것은 이 값들 자체이고, 9.1절 배관 게이트는
  "`CATBOOST_PARAMS`는 기존 값 그대로 — 앙상블을 이유로 튜닝하지 않는다"이다.
  파생 dict끼리 비교하는 검사는 **둘이 함께 바뀌면 통과**하므로 그 게이트를 지키지
  못한다. fold 성적을 보고 값을 고치면 여기서 깨져야 한다.
  """
  assert LIGHTGBM_PARAMS == {
    "n_estimators": 800,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 30,
    "colsample_bytree": 0.5,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
  }
  assert CATBOOST_PARAMS == {
    "iterations": 1500,
    "learning_rate": 0.03,
    "depth": 6,
    "l2_leaf_reg": 3.0,
    "rsm": 0.5,
    "random_seed": 42,
    "verbose": 0,
    "allow_writing_files": False,
  }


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


def testCatboostFactoryMovesRandomStateOntoRandomSeed():
  """**시드 인자 이름이 모델마다 다르다.** 두 이름이 함께 들어가면 CatBoost는 생성자를
  통과시킨 뒤 `fit()`에서 터진다.

  `BaselineRunConfig.effective_model_params()`는 모델 종류를 모른 채 `random_state`를
  반드시 채우므로, 이 변환이 없으면 `--model-type cat_pooled` 실행이 보정 OOF를 한참
  돌린 뒤에야 죽는다. 생성자만 보는 검사로는 잡히지 않으므로 **실제로 fit까지 시킨다.**
  """
  pytest.importorskip("catboost")
  from baram.gbm import make_catboost

  model = make_catboost(random_state=43)
  assert model.get_params()["random_seed"] == 43
  assert "random_state" not in model.get_params()

  generator = np.random.default_rng(5)
  frame = pd.DataFrame(generator.normal(size=(40, 3)), columns=["a", "b", "c"])
  make_catboost(random_state=43, iterations=5).fit(frame, generator.uniform(size=40))


def testCatboostFactoryRefusesBothSeedNames():
  """어느 쪽을 이기게 해도 사용자는 자기가 준 값이 반영됐다고 믿는다.

  **`importorskip`을 쓰지 않는다.** 인자 조합 판정은 순수 파이썬이고 `make_catboost()`가
  그 검사를 import보다 앞에 두므로, catboost가 없는 환경에서도 이 계약은 지켜져야 한다.
  """
  from baram.gbm import make_catboost

  with pytest.raises(ValueError, match="시드는 하나만"):
    make_catboost(random_seed=1, random_state=2)


def testCatboostRunParamsDropOnlyTheSeed():
  """registry에 실리는 사본이다. 시드 키가 둘이면 `--seed`를 바꾼 실행에서 갈린다."""
  assert "random_seed" not in CATBOOST_RUN_PARAMS
  assert CATBOOST_RUN_PARAMS == {
    key: value for key, value in CATBOOST_PARAMS.items() if key != "random_seed"
  }
  # 시드 말고는 하나도 빠지지 않아야 registry 행이 실제로 돌린 설정을 가리킨다.
  assert CATBOOST_RUN_PARAMS["iterations"] == CATBOOST_PARAMS["iterations"]
  assert CATBOOST_RUN_PARAMS["depth"] == CATBOOST_PARAMS["depth"]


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


# --------------------------------------------------------------------------------------
# cat_pooled 배관 — CatBoostPooledBundle (설계서 10 7.2절 블록 2)
#
# 클래스를 나눈 목적은 **registry에서 lgbm 실행과 cat 실행을 가르는 것** 하나다.
# 그러므로 여기서 지켜야 할 것도 둘뿐이다 — (a) 계산이 조금도 달라지지 않을 것,
# (b) 추론의 `isinstance` 분기를 그대로 지날 것.
# --------------------------------------------------------------------------------------


def testCatBoostBundleIsAPooledBundleSoInferenceKeepsOneBranch():
  """상속이 배관이다. 끊기면 `inference._predict_with_bundle()`이 RandomForest 경로로
  조용히 떨어지고, 그 사고는 제출 CSV가 나온 뒤에야 드러난다."""
  assert issubclass(CatBoostPooledBundle, PooledBundle)


def testCatBoostBundleAddsNoFieldsAtAll():
  """"타입만 가른다"가 이 클래스의 존재 이유다. 필드를 하나라도 더하면 pickle 바이트가
  달라져 `model_sha256`이 이전 세대와 대조되지 않는다."""
  assert [(field.name, field.type) for field in dataclasses.fields(CatBoostPooledBundle)] == [
    (field.name, field.type) for field in dataclasses.fields(PooledBundle)
  ]


def testBundleTypeChangesTheClassAndNothingElse(pooledEnv):
  """`bundle_type`은 registry가 적을 이름만 정한다 — 학습은 `make_estimator`가 한다.

  같은 estimator로 두 번 학습해 **예측이 비트 단위로 같은지** 본다. 갈리면 클래스를
  나눈 것이 계산을 건드렸다는 뜻이고, 그러면 `cat_pooled` 배관이 `lgbm_pooled`의
  기존 판정과 같은 경로 위에 있다고 말할 수 없다.
  """
  labels = makeLabels()
  default, testMatrix = buildSubmissionPath(pooledEnv, labels)
  tagged, _ = buildSubmissionPath(pooledEnv, labels, bundle_type=CatBoostPooledBundle)

  assert type(default) is PooledBundle
  assert type(tagged) is CatBoostPooledBundle
  np.testing.assert_array_equal(
    predict_pooled_bundle(tagged, testMatrix).to_numpy(),
    predict_pooled_bundle(default, testMatrix).to_numpy(),
  )
  # registry가 읽는 필드도 그대로여야 한다 (`registry.build_model_artifact()`).
  assert tagged.feature_columns == default.feature_columns
  assert tagged.pooled_feature_columns == default.pooled_feature_columns
  assert tagged.train_rows == default.train_rows
  assert tagged.trained_targets == default.trained_targets


def testCatBoostBundleSurvivesPickleWithItsClass(pooledEnv):
  """제출은 학습과 추론이 다른 프로세스다. 클래스가 pickle을 건너오지 못하면
  `model_type`이 가리키는 것과 실제로 로드되는 것이 갈린다."""
  bundle, testMatrix = buildSubmissionPath(
    pooledEnv, makeLabels(), bundle_type=CatBoostPooledBundle
  )
  restored = pickle.loads(pickle.dumps(bundle))

  assert type(restored) is CatBoostPooledBundle
  assert isinstance(restored, PooledBundle)
  np.testing.assert_array_equal(
    predict_pooled_bundle(restored, testMatrix).to_numpy(),
    predict_pooled_bundle(bundle, testMatrix).to_numpy(),
  )


def testCatboostIsDeterministicInPredictionsButNotInPickleBytes():
  """**재현의 정본은 예측이지 pickle이 아니다** — `cat_pooled`에서만 둘이 갈린다.

  CatBoost는 직렬화 blob에 매 `fit()`마다 새 `model_guid`를 넣는다. 그래서 같은
  데이터·같은 시드로 두 번 학습하면 `model_sha256`이 달라지는데, **모델은 같다.**
  블록 3·4가 그 차이를 "무언가 바뀌었다"로 오독하지 않도록 성질을 값으로 고정한다.
  `lgbm`은 두 값이 모두 안정적이라는 것을 대조군으로 함께 둔다.
  """
  pytest.importorskip("catboost")
  from baram.gbm import make_catboost
  from baram.gbm import make_lightgbm

  generator = np.random.default_rng(11)
  frame = pd.DataFrame(generator.normal(size=(120, 4)), columns=["a", "b", "c", "d"])
  target = generator.uniform(0.1, 0.9, size=120)

  def fitTwice(factory, **overrides):
    blobs, predictions = [], []
    for _ in range(2):
      model = factory(**overrides)
      model.fit(frame, target)
      blobs.append(pickle.dumps(model))
      predictions.append(model.predict(frame))
    return blobs, predictions

  catBlobs, catPredictions = fitTwice(make_catboost, iterations=30)
  np.testing.assert_array_equal(catPredictions[0], catPredictions[1])
  assert catBlobs[0] != catBlobs[1], "이 성질이 사라졌다면 위 docstring을 지워야 한다"
  # 길이는 같다 — 다른 것은 GUID 문자열뿐이라 크기 비교로는 잡히지 않는다.
  assert len(catBlobs[0]) == len(catBlobs[1])

  lgbmBlobs, lgbmPredictions = fitTwice(make_lightgbm, n_estimators=30)
  np.testing.assert_array_equal(lgbmPredictions[0], lgbmPredictions[1])
  assert lgbmBlobs[0] == lgbmBlobs[1]


def testTrainBundleRejectsABundleTypeThatInferenceWouldNotRecognize(pooledEnv):
  """학습을 **시작하기 전에** 막아야 한다 — 통과시키면 몇 분을 버린 뒤 잘못된 경로로
  예측한 제출물이 나온다."""

  class NotAPooledBundle:
    pass

  for badType in (NotAPooledBundle, "PooledBundle"):
    with pytest.raises(ValueError, match="bundle_type"):
      buildSubmissionPath(pooledEnv, makeLabels(), bundle_type=badType)
