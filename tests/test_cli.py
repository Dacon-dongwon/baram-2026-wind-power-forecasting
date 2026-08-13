import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from baram.calibration import APPLIED_BIAS_GRID
from baram.inference import main as inferenceMain
from baram.inference import _validate_output_paths as validateInferenceOutputPaths
from baram.inference import write_submission_after_validation
from baram.metrics import CAPACITY_KWH
from baram.gbm import CatBoostPooledBundle
from baram.gbm import LIGHTGBM_L1_MCS15_PARAMS
from baram.gbm import LIGHTGBM_L1_PARAMS
from baram.gbm import LIGHTGBM_PARAMS
from baram.train import DEFAULT_MODEL_TYPE
from baram.train import MODEL_TYPES
from baram.train import POOLED_MODEL_BUILDERS
from baram.train import POOLED_MODEL_TYPES
from baram.train import PooledModelBuilder
from baram.train import build_parser as buildParser
from baram.train import main as trainMain
from baram.train import _build_run_config as buildRunConfig
from baram.train import _validate_output_paths as validateTrainOutputPaths
from baram.validation import EXPECTED_SUBMISSION_ROWS


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def makeSampleSubmission(rowCount=EXPECTED_SUBMISSION_ROWS):
  forecastTimes = pd.date_range("2025-01-01 01:00:00", periods=rowCount, freq="h")
  return pd.DataFrame(
    {
      "forecast_id": [f"forecast_{index:04d}" for index in range(1, rowCount + 1)],
      "forecast_kst_dtm": forecastTimes.strftime("%Y-%m-%d %H:%M:%S"),
      "kpx_group_1": 0.0,
      "kpx_group_2": 0.0,
      "kpx_group_3": 0.0,
    }
  )


def makeValidSubmission():
  submission = makeSampleSubmission().copy()
  submission["kpx_group_1"] = 100.0
  submission["kpx_group_2"] = 200.0
  submission["kpx_group_3"] = 300.0
  return submission


OFFICIAL_GRID_COUNTS = {"ldaps": 16, "gfs": 9}


def makeWeatherFrame(times, values, source="ldaps"):
  """공식 grid 수 계약(LDAPS 16 / GFS 9)을 만족하는 합성 NWP frame."""
  rows = []
  for timeIndex, forecastTime in enumerate(pd.to_datetime(times)):
    for gridId in range(1, OFFICIAL_GRID_COUNTS[source] + 1):
      value = float(values[timeIndex] + gridId)
      rows.append(
        {
          "forecast_kst_dtm": forecastTime,
          "data_available_kst_dtm": forecastTime - pd.Timedelta(hours=12),
          "grid_id": gridId,
          "latitude": 37.0 + gridId * 0.01,
          "longitude": 128.0 + gridId * 0.01,
          "heightAboveGround_10_10u": value,
          "heightAboveGround_10_10v": value * 2,
        }
      )
  return pd.DataFrame(rows)


def makeCalibrationLabels(hours=72):
  """보정 fit이 지날 만큼의 라벨.

  `--calibration`은 학습 창을 4블록으로 나눠 뒤 3블록을 OOF로 예측하므로, 5행짜리
  기본 fixture로는 블록마다 학습 행이 한둘밖에 남지 않는다. 채점 대상(설비용량 10%
  이상) 행도 충분해야 보정을 fit할 수 있다.
  """
  times = pd.date_range("2024-01-01 01:00:00", periods=hours, freq="h")
  generator = pd.Series(range(hours))
  frame = pd.DataFrame({"kst_dtm": times})
  for target, capacity in CAPACITY_KWH.items():
    # 결정적 톱니 — 시드에 기대지 않고도 채점 행이 골고루 생긴다.
    factor = 0.25 + 0.55 * ((generator * 7 + len(target)) % 11) / 10.0
    frame[target] = (factor * capacity).to_numpy()
  frame.loc[frame.index[:2], "kpx_group_3"] = None
  return frame


def createRegisteredModelFiles(tmp_path, *, modelType=None, labels=None, extraArgs=()):
  if labels is None:
    times = pd.date_range("2024-01-01 01:00:00", periods=5, freq="h")
    labels = pd.DataFrame(
      {
        "kst_dtm": times,
        "kpx_group_1": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0],
        "kpx_group_2": [2000.0, 3000.0, 4000.0, 5000.0, 6000.0],
        "kpx_group_3": [None, None, 3000.0, 4000.0, 5000.0],
      }
    )
  times = pd.to_datetime(labels["kst_dtm"])
  # 5행 fixture에서 [1..5]·[10..50]과 같은 값이라 기존 테스트의 입력이 바뀌지 않는다.
  ldapsValues = [index + 1 for index in range(len(labels))]
  gfsValues = [value * 10 for value in ldapsValues]
  labelsPath = tmp_path / "train_labels.csv"
  ldapsPath = tmp_path / "ldaps_train.csv"
  gfsPath = tmp_path / "gfs_train.csv"
  manifestPath = tmp_path / "MANIFEST.md"
  modelPath = tmp_path / "baseline.pkl"
  registryPath = tmp_path / "run_registry.csv"
  labels.to_csv(labelsPath, index=False, encoding="utf-8-sig")
  makeWeatherFrame(times, ldapsValues).to_csv(ldapsPath, index=False, encoding="utf-8-sig")
  makeWeatherFrame(times, gfsValues, source="gfs").to_csv(gfsPath, index=False, encoding="utf-8-sig")
  manifestPath.write_text("synthetic manifest", encoding="utf-8")

  argv = [
    "--run",
    "--train-labels", str(labelsPath),
    "--ldaps-train", str(ldapsPath),
    "--gfs-train", str(gfsPath),
    "--model-output", str(modelPath),
    "--registry-output", str(registryPath),
    "--data-manifest", str(manifestPath),
    "--git-commit", "abcdef123456",
    "--experiment-id", "cli_registry_smoke",
  ]
  if modelType is None:
    # RandomForest 경로는 학습을 가볍게 만들려고 tree 수를 줄인다. lgbm_pooled는
    # 하이퍼파라미터가 고정이라 같은 인자를 받지 않는다.
    argv += ["--n-estimators", "4", "--n-jobs", "1"]
  else:
    argv += ["--model-type", modelType]
  argv += list(extraArgs)

  status = trainMain(argv)
  return {
    "status": status,
    "model": modelPath,
    "metadata": modelPath.with_name(f"{modelPath.name}.metadata.json"),
    "registry": registryPath,
  }


def makeInferenceInputs(tmp_path):
  """추론 CLI가 요구하는 test 입력 세 벌을 만든다."""
  sample = makeSampleSubmission()
  forecastTimes = pd.to_datetime(sample["forecast_kst_dtm"])
  paths = {
    "sample": tmp_path / "sample_submission.csv",
    "ldaps": tmp_path / "ldaps_test.csv",
    "gfs": tmp_path / "gfs_test.csv",
  }
  sample.to_csv(paths["sample"], index=False, encoding="utf-8-sig")
  values = range(EXPECTED_SUBMISSION_ROWS)
  makeWeatherFrame(forecastTimes, values).to_csv(paths["ldaps"], index=False, encoding="utf-8-sig")
  makeWeatherFrame(forecastTimes, values, source="gfs").to_csv(
    paths["gfs"], index=False, encoding="utf-8-sig"
  )
  return paths


def testTrainAndInferenceDefaultEntrypointsDoNotCreateArtifacts(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)

  assert trainMain([]) == 0
  assert inferenceMain([]) == 0

  assert list(tmp_path.iterdir()) == []


def testScriptEntrypointsRunDryWithoutPythonpath(tmp_path):
  for scriptPath in [
    PROJECT_ROOT / "src" / "baram" / "train.py",
    PROJECT_ROOT / "src" / "baram" / "inference.py",
  ]:
    result = subprocess.run(
      [sys.executable, str(scriptPath)],
      cwd=tmp_path,
      capture_output=True,
      text=True,
      check=False,
    )
    assert result.returncode == 0, result.stderr

  assert list(tmp_path.iterdir()) == []


def testTrainRunWritesModelSidecarAndRegistryWithExactHashes(tmp_path):
  paths = createRegisteredModelFiles(tmp_path)
  modelPath = paths["model"]
  metadataPath = paths["metadata"]
  metadataBytes = metadataPath.read_bytes()
  metadata = json.loads(metadataBytes.decode("utf-8"))
  registry = pd.read_csv(paths["registry"], encoding="utf-8-sig")
  row = registry.iloc[0]

  assert paths["status"] == 0
  assert metadata["model"]["model_sha256"] == hashlib.sha256(modelPath.read_bytes()).hexdigest()
  assert row["metadata_sha256"] == hashlib.sha256(metadataBytes).hexdigest()
  assert row["model_sha256"] == metadata["model"]["model_sha256"]
  assert row["run_id"] == metadata["run_id"]
  assert row["status"] == "trained"


def testInferenceRunLoadsRegisteredSidecarAndUpdatesValidatedSubmissionHash(tmp_path):
  paths = createRegisteredModelFiles(tmp_path)
  inputs = makeInferenceInputs(tmp_path)
  submissionPath = tmp_path / "submission.csv"

  status = inferenceMain(
    [
      "--run",
      "--model-input", str(paths["model"]),
      "--model-metadata", str(paths["metadata"]),
      "--run-registry", str(paths["registry"]),
      "--sample-submission", str(inputs["sample"]),
      "--ldaps-test", str(inputs["ldaps"]),
      "--gfs-test", str(inputs["gfs"]),
      "--submission-output", str(submissionPath),
      "--encoding", "utf-8-sig",
    ]
  )

  registry = pd.read_csv(paths["registry"], encoding="utf-8-sig")
  row = registry.iloc[0]
  savedBytes = submissionPath.read_bytes()
  assert status == 0
  assert row["status"] == "submission_validated"
  assert row["submission_filename"] == submissionPath.as_posix()
  assert row["submission_sha256"] == hashlib.sha256(savedBytes).hexdigest()
  assert row["submission_rows"] == EXPECTED_SUBMISSION_ROWS
  assert row["submission_encoding"] == "utf-8-sig"


def testCliRejectsArtifactPathCollisions(tmp_path):
  modelPath = tmp_path / "baseline.pkl"
  with pytest.raises(ValueError, match="서로 달라야"):
    validateTrainOutputPaths(
      SimpleNamespace(
        model_output=modelPath,
        metadata_output=None,
        registry_output=modelPath,
      )
    )

  registryPath = tmp_path / "run_registry.csv"
  with pytest.raises(ValueError, match="충돌"):
    validateInferenceOutputPaths(
      SimpleNamespace(
        model_input=modelPath,
        model_metadata=None,
        run_registry=registryPath,
        sample_submission=tmp_path / "sample.csv",
        ldaps_test=tmp_path / "ldaps.csv",
        gfs_test=tmp_path / "gfs.csv",
        submission_output=registryPath,
      )
    )


def testInferenceWriterDoesNotSaveWhenValidatorFails(tmp_path):
  sampleSubmission = makeSampleSubmission()
  brokenSubmission = makeValidSubmission()
  brokenSubmission.loc[0, "kpx_group_3"] = CAPACITY_KWH["kpx_group_3"] + 1
  outputPath = tmp_path / "submission.csv"

  with pytest.raises(ValueError, match="capacity"):
    write_submission_after_validation(brokenSubmission, sampleSubmission, outputPath)

  assert not outputPath.exists()


def testDefaultModelTypeStaysRandomForest(tmp_path):
  """기본값은 계약이다. 기존 실행 명령이 조용히 다른 모델을 학습하면 registry의 과거
  행과 비교할 수 없다."""
  paths = createRegisteredModelFiles(tmp_path)
  metadata = json.loads(paths["metadata"].read_bytes().decode("utf-8"))

  assert metadata["model"]["model_type"] == "RandomForestBaselineBundle"
  assert metadata["config"]["model_params"]["n_estimators"] == 4


def testPooledTrainRunRecordsPooledBundleWithFixedHyperparameters(tmp_path):
  pytest.importorskip("lightgbm")
  from baram.gbm import LIGHTGBM_PARAMS

  paths = createRegisteredModelFiles(tmp_path, modelType="lgbm_pooled")
  metadata = json.loads(paths["metadata"].read_bytes().decode("utf-8"))
  registry = pd.read_csv(paths["registry"], encoding="utf-8-sig")

  assert paths["status"] == 0
  assert metadata["model"]["model_type"] == "PooledBundle"
  assert registry.iloc[0]["model_type"] == "PooledBundle"
  # 고정 하이퍼파라미터가 그대로 실려야 registry 행이 실제로 돌린 설정을 가리킨다.
  assert metadata["config"]["model_params"]["n_estimators"] == LIGHTGBM_PARAMS["n_estimators"]
  assert metadata["config"]["model_params"]["num_leaves"] == LIGHTGBM_PARAMS["num_leaves"]
  # `effective_model_params()`가 random_state를 --seed로 덮는다.
  assert metadata["config"]["model_params"]["random_state"] == 42
  # pooled는 모델이 하나지만 metadata는 target별 학습 행 수를 그대로 적어야 한다.
  assert metadata["model"]["target_train_rows"]["kpx_group_1"] == 5
  assert metadata["model"]["target_train_rows"]["kpx_group_3"] == 3
  assert set(metadata["model"]["target_model_types"].values()) == {"LGBMRegressor"}


def testPooledInferenceWritesValidatedSubmissionFromTheSameBundle(tmp_path):
  """모델 종류를 인자로 받지 않는다 — 추론은 pickle이 무엇인지 보고 경로를 고른다."""
  pytest.importorskip("lightgbm")
  paths = createRegisteredModelFiles(tmp_path, modelType="lgbm_pooled")
  inputs = makeInferenceInputs(tmp_path)
  submissionPath = tmp_path / "submission.csv"

  status = inferenceMain(
    [
      "--run",
      "--model-input", str(paths["model"]),
      "--model-metadata", str(paths["metadata"]),
      "--run-registry", str(paths["registry"]),
      "--sample-submission", str(inputs["sample"]),
      "--ldaps-test", str(inputs["ldaps"]),
      "--gfs-test", str(inputs["gfs"]),
      "--submission-output", str(submissionPath),
    ]
  )

  registry = pd.read_csv(paths["registry"], encoding="utf-8-sig")
  row = registry.iloc[0]
  submission = pd.read_csv(submissionPath, encoding="utf-8-sig")
  assert status == 0
  assert row["status"] == "submission_validated"
  assert row["submission_sha256"] == hashlib.sha256(submissionPath.read_bytes()).hexdigest()
  assert len(submission) == EXPECTED_SUBMISSION_ROWS
  for target, capacity in CAPACITY_KWH.items():
    assert submission[target].between(0, capacity).all()


def testPooledRefusesRandomForestHyperparameterArguments():
  """조용히 무시하면 사용자는 자기가 준 값이 반영됐다고 믿는다.

  **두 pooled 모델을 함께 돈다.** `cat_pooled`를 더하면서 가드가 한쪽에만 남으면
  "앙상블을 이유로 하이퍼파라미터를 튜닝하지 않는다"(설계서 10 2.1절)가 CatBoost
  쪽에서만 뚫린다.
  """
  for modelType in POOLED_MODEL_TYPES:
    for argument in (["--n-estimators", "4"], ["--n-jobs", "1"]):
      with pytest.raises(SystemExit) as excinfo:
        trainMain(["--model-type", modelType, *argument])
      assert excinfo.value.code == 2


def testModelTypesGainCatPooledWithoutMovingTheDefault():
  """`cat_pooled`·`lgbm_pooled_l1`을 더하는 것은 튜플에 항목을 넣는 것이지 기본값을
  옮기는 것이 아니다 (설계서 10 9.1절 · 설계서 14 3.2절). 기본값이 움직이면 인자 없는
  기존 실행이 조용히 다른 모델을 학습한다."""
  assert DEFAULT_MODEL_TYPE == "rf"
  assert MODEL_TYPES == (
    "rf", "lgbm_pooled", "cat_pooled", "lgbm_pooled_l1", "lgbm_pooled_l1_mcs15")
  assert POOLED_MODEL_TYPES == (
    "lgbm_pooled", "cat_pooled", "lgbm_pooled_l1", "lgbm_pooled_l1_mcs15")


def testL1VariantIsDerivedWithoutMutatingTheControlConstant():
  """**M14가 연 축은 `objective` 하나이고, 통제군 상수는 그대로여야 한다.**

  `LIGHTGBM_PARAMS`가 움직이면 노트북 16·19~22의 아홉 fold 재현 게이트가 전부 깨진다 —
  그 게이트는 절대차 `0.0`을 요구하므로 파라미터가 하나만 달라져도 조용히가 아니라
  요란하게 실패한다. 그러나 실패하는 시점이 노트북 재실행 때이므로, 여기서 값으로
  지켜 두면 커밋 시점에 잡힌다.
  """
  assert "objective" not in LIGHTGBM_PARAMS, "통제군은 LightGBM 기본값(L2)을 쓴다"
  assert LIGHTGBM_L1_PARAMS["objective"] == "l1"

  derived = {key: value for key, value in LIGHTGBM_L1_PARAMS.items() if key != "objective"}
  assert derived == LIGHTGBM_PARAMS, "objective 말고 다른 것이 함께 바뀌었다"

  builder = POOLED_MODEL_BUILDERS["lgbm_pooled_l1"]
  assert builder.bundle_type is POOLED_MODEL_BUILDERS["lgbm_pooled"].bundle_type
  assert builder.run_params is LIGHTGBM_L1_PARAMS

  # 둘째 변형은 `l1` 위에서 `min_child_samples` 하나만 더 움직인다.
  assert LIGHTGBM_L1_MCS15_PARAMS["objective"] == "l1"
  assert LIGHTGBM_L1_MCS15_PARAMS["min_child_samples"] == 15
  assert LIGHTGBM_PARAMS["min_child_samples"] == 30, "통제군은 30이다"
  onlyChild = {
    key: value for key, value in LIGHTGBM_L1_MCS15_PARAMS.items()
    if key != "min_child_samples"
  }
  assert onlyChild == {
    key: value for key, value in LIGHTGBM_L1_PARAMS.items() if key != "min_child_samples"
  }, "min_child_samples 말고 다른 것이 함께 바뀌었다"


def testEveryPooledModelDrawsItsParamsFromTheBuilderTable():
  """**표가 단일 출처라는 주장을 값으로 지킨다.**

  `_build_run_config()`가 모델 이름을 다시 비교하면, 표에 항목만 추가한 사람은 그
  갈래를 잊는다. 그때 pooled 모델이 `else`로 떨어져 RandomForest 하이퍼파라미터로
  학습하면서 registry에는 그 RF 설정이 적히고, `--n-estimators`가 CLI에서 막혀 있으므로
  **사용자가 눈치챌 단서가 없다.** 그래서 실재하지 않는 셋째 모델을 표에 끼워 넣어
  갈래가 따라오는지 직접 확인한다.
  """
  randomForestParams = buildRunConfig(
    buildParser().parse_args(["--model-type", "rf"])
  ).effective_model_params()
  assert randomForestParams == {"n_estimators": 120, "n_jobs": -1, "random_state": 42}

  for modelType, builder in POOLED_MODEL_BUILDERS.items():
    args = buildParser().parse_args(["--model-type", modelType])
    params = buildRunConfig(args).effective_model_params()
    assert params == {**builder.run_params, "random_state": 42}
    assert params != randomForestParams, f"{modelType}가 RandomForest 기본값으로 떨어졌다"

  sentinel = PooledModelBuilder(object(), CatBoostPooledBundle, "SENTINEL_PARAMS", {"depth": 99})
  POOLED_MODEL_BUILDERS["sentinel_pooled"] = sentinel
  try:
    args = buildParser().parse_args([])
    args.model_type = "sentinel_pooled"
    assert buildRunConfig(args).effective_model_params() == {"depth": 99, "random_state": 42}
  finally:
    del POOLED_MODEL_BUILDERS["sentinel_pooled"]


def testSeedReachesBothTheRecordAndTheEstimator(tmp_path):
  """`--seed`가 기본값 42라 `random_state == 42`는 시드가 소실돼도 성립한다. 기본값이
  아닌 시드로 재야 배관이 실제로 잇는지 알 수 있다.

  **블록 3의 E1은 축이 시드 하나다**(seed 42·43·44 평균). 배관 어딘가에서 시드가
  소실되면 세 구성원이 전부 같은 모델이 되어 `Δ(E1) = 0`이 나오고, 노트북 22는 그것을
  "시드 평균이 무력하다"는 **측정 결과로 읽는다.** 사전 등록된 가설이 배관 버그로
  반증되는 사고라 여기서 막는다.
  """
  pytest.importorskip("catboost")
  from baram.gbm import make_catboost
  from baram.gbm import make_lightgbm

  paths = createRegisteredModelFiles(
    tmp_path, modelType="cat_pooled", extraArgs=("--seed", "43")
  )
  metadata = json.loads(paths["metadata"].read_bytes().decode("utf-8"))
  assert metadata["seed"] == 43
  assert metadata["config"]["model_params"]["random_state"] == 43
  assert "random_seed" not in metadata["config"]["model_params"]

  # 그리고 그 기록이 estimator까지 도달한다 — 두 팩토리 모두 `random_state`로 받는다.
  assert make_catboost(**metadata["config"]["model_params"]).get_params()["random_seed"] == 43
  assert make_lightgbm(random_state=43).get_params()["random_state"] == 43


def testCatPooledTrainRunRecordsCatBoostBundleWithFixedHyperparameters(tmp_path):
  """registry가 `lgbm` 실행과 `cat` 실행을 구분할 수 있어야 앙상블 구성원을 되짚는다."""
  pytest.importorskip("catboost")
  from baram.gbm import CATBOOST_PARAMS

  paths = createRegisteredModelFiles(tmp_path, modelType="cat_pooled")
  metadata = json.loads(paths["metadata"].read_bytes().decode("utf-8"))
  registry = pd.read_csv(paths["registry"], encoding="utf-8-sig")
  modelParams = metadata["config"]["model_params"]

  assert paths["status"] == 0
  assert metadata["model"]["model_type"] == "CatBoostPooledBundle"
  assert registry.iloc[0]["model_type"] == "CatBoostPooledBundle"
  assert set(metadata["model"]["target_model_types"].values()) == {"CatBoostRegressor"}
  # 고정 하이퍼파라미터가 그대로 실려야 registry 행이 실제로 돌린 설정을 가리킨다.
  assert modelParams["iterations"] == CATBOOST_PARAMS["iterations"]
  assert modelParams["depth"] == CATBOOST_PARAMS["depth"]
  # **시드 키는 하나뿐이어야 한다.** 둘이면 `--seed`를 바꾼 실행에서 기록이 갈리고,
  # registry가 실제로 학습한 시드와 다른 값을 가리킨다.
  assert modelParams["random_state"] == 42
  assert "random_seed" not in modelParams
  # pooled는 모델이 하나지만 metadata는 target별 학습 행 수를 그대로 적어야 한다.
  assert metadata["model"]["target_train_rows"]["kpx_group_1"] == 5
  assert metadata["model"]["target_train_rows"]["kpx_group_3"] == 3


def testCatPooledInferencePredictsThroughTheSharedPooledBranch(tmp_path):
  """`CatBoostPooledBundle`은 `PooledBundle`의 하위 클래스라 추론에 갈래를 더하지 않았다.
  그 상속이 끊기면 여기서 RandomForest 경로로 떨어져 컬럼 대조에서 터진다."""
  pytest.importorskip("catboost")
  paths = createRegisteredModelFiles(tmp_path, modelType="cat_pooled")
  inputs = makeInferenceInputs(tmp_path)
  submission = runPooledInference(tmp_path, paths, inputs, "submission_cat.csv")

  registry = pd.read_csv(paths["registry"], encoding="utf-8-sig")
  assert registry.iloc[0]["status"] == "submission_validated"
  assert len(submission) == EXPECTED_SUBMISSION_ROWS
  for target, capacity in CAPACITY_KWH.items():
    assert submission[target].between(0, capacity).all()


def runPooledInference(tmp_path, paths, inputs, submissionName):
  submissionPath = tmp_path / submissionName
  status = inferenceMain(
    [
      "--run",
      "--model-input", str(paths["model"]),
      "--model-metadata", str(paths["metadata"]),
      "--run-registry", str(paths["registry"]),
      "--sample-submission", str(inputs["sample"]),
      "--ldaps-test", str(inputs["ldaps"]),
      "--gfs-test", str(inputs["gfs"]),
      "--submission-output", str(submissionPath),
    ]
  )
  assert status == 0
  return pd.read_csv(submissionPath, encoding="utf-8-sig")


def createCalibratedModelFiles(
  tmp_path, *, calibration="bias_metric", biasGrid=None, modelType="lgbm_pooled"
):
  suffix = calibration if biasGrid is None else f"{calibration}_{biasGrid}"
  root = tmp_path / f"calibration_{modelType}_{suffix}"
  root.mkdir()
  extraArgs = ("--calibration", calibration)
  if biasGrid is not None:
    extraArgs += ("--bias-grid", biasGrid)
  return createRegisteredModelFiles(
    root,
    modelType=modelType,
    labels=makeCalibrationLabels(),
    extraArgs=extraArgs,
  )


def testCalibrationRecordsBothGridsAndFitsOnlyInsideTheTrainingWindow(tmp_path):
  """제출 metadata만 읽고도 "무엇을 어디서 fit했는가"가 확인돼야 한다."""
  pytest.importorskip("lightgbm")
  paths = createCalibratedModelFiles(tmp_path)
  metadata = json.loads(paths["metadata"].read_bytes().decode("utf-8"))
  record = metadata["model"]["calibration"]
  fit = record["fit"]

  assert metadata["schema_version"] == "1.2"
  assert record["applied"]["name"] == "bias_metric"
  assert set(record["applied"]["params"]) == {"b"}
  # 좁은 쪽을 적용하고 확장 그리드는 기록만 한다 (사용자 결정).
  assert fit["applied_grid"] == "narrow"
  assert set(fit["grids"]) == {"narrow", "wide"}
  assert fit["grids"]["narrow"]["min"] == pytest.approx(-0.060)
  assert fit["grids"]["wide"]["min"] == pytest.approx(-0.120)
  assert record["applied"]["params"] == fit["grids"]["narrow"]["params"]
  # OOF가 학습 창 밖을 보지 않았다는 것이 metadata에 남아야 한다 (설계서 06 2.2절).
  assert fit["procedure"] == "inner_oof_blocks"
  assert len(fit["oof_blocks"]) == fit["blocks"] - 1
  assert all(block["overlap_rows"] == 0 for block in fit["oof_blocks"])
  windowStart = pd.Timestamp(fit["train_start_kst"])
  windowEnd = pd.Timestamp(fit["train_end_kst"])
  for block in fit["oof_blocks"]:
    assert windowStart <= pd.Timestamp(block["train_start_kst"])
    assert pd.Timestamp(block["train_end_kst"]) < pd.Timestamp(block["oof_start_kst"])
    assert pd.Timestamp(block["oof_end_kst"]) <= windowEnd


def testCalibratedInferenceShiftsPredictionsByExactlyTheRecordedBias(tmp_path):
  """추론이 **기록된 값 그대로** 적용했는지를 예측값 차이로 직접 잰다.

  두 실행의 outer 모델은 같은 데이터·같은 seed라 보정 전 예측이 동일하다. 그래서
  차이가 남는다면 그것은 보정뿐이고, 그 크기가 `b × 설비용량`이어야 한다.
  """
  pytest.importorskip("lightgbm")
  inputs = makeInferenceInputs(tmp_path)
  plainPaths = createCalibratedModelFiles(tmp_path, calibration="none")
  calibratedPaths = createCalibratedModelFiles(tmp_path, calibration="bias_metric")

  plain = runPooledInference(tmp_path, plainPaths, inputs, "submission_none.csv")
  calibrated = runPooledInference(tmp_path, calibratedPaths, inputs, "submission_bias.csv")

  metadata = json.loads(calibratedPaths["metadata"].read_bytes().decode("utf-8"))
  bias = metadata["model"]["calibration"]["applied"]["params"]["b"]
  assert bias != 0.0

  for target, capacity in CAPACITY_KWH.items():
    expected = (plain[target] / capacity + bias).clip(0.0, 1.0) * capacity
    assert calibrated[target].to_numpy() == pytest.approx(expected.to_numpy(), abs=1e-6)
    assert calibrated[target].between(0, capacity).all()


def testCalibrationNoneLeavesTheBlockOnePathUntouched(tmp_path):
  """`--calibration none`은 기록도 남기지 않는다 — 보정을 끈 실행과 없던 세대가 같아야 한다."""
  pytest.importorskip("lightgbm")
  inputs = makeInferenceInputs(tmp_path)
  explicitPaths = createCalibratedModelFiles(tmp_path, calibration="none")
  metadata = json.loads(explicitPaths["metadata"].read_bytes().decode("utf-8"))

  assert metadata["model"]["calibration"] is None
  # 기본값도 none이므로 인자를 주지 않은 실행과 예측이 같아야 한다.
  defaultRoot = tmp_path / "default_calibration"
  defaultRoot.mkdir()
  defaultPaths = createRegisteredModelFiles(
    defaultRoot, modelType="lgbm_pooled", labels=makeCalibrationLabels()
  )
  explicit = runPooledInference(tmp_path, explicitPaths, inputs, "submission_explicit.csv")
  default = runPooledInference(tmp_path, defaultPaths, inputs, "submission_default.csv")

  assert json.loads(defaultPaths["metadata"].read_bytes().decode("utf-8"))["model"]["calibration"] is None
  for target in CAPACITY_KWH:
    assert explicit[target].to_numpy() == pytest.approx(default[target].to_numpy(), abs=0.0)


def testBiasGridDefaultsToNarrowAndChangesOnlyWhatIsApplied(tmp_path):
  """`--bias-grid`는 **적용할 그리드만** 고른다 — 재는 대상은 어느 쪽이든 같다.

  M9는 이 플래그를 일부러 넣지 않았다(설계서 07 7절 7번). CLI에 그리드 선택이 없으면
  "fold 성적을 보고 넓혀 제출하는 것"이 코드 수준에서 불가능하기 때문이다. 다시 넣으면서
  지켜야 하는 것이 이 테스트다 — 기본값이 `narrow`라 인자 없는 실행이 이전과 같고,
  사전 등록 상수 `APPLIED_BIAS_GRID`가 플래그로 흔들리지 않는다(설계서 09 7.3절).
  """
  pytest.importorskip("lightgbm")
  narrow = json.loads(createCalibratedModelFiles(tmp_path)["metadata"].read_bytes().decode("utf-8"))
  wide = json.loads(
    createCalibratedModelFiles(tmp_path, biasGrid="wide")["metadata"].read_bytes().decode("utf-8")
  )
  narrowFit = narrow["model"]["calibration"]["fit"]
  wideFit = wide["model"]["calibration"]["fit"]

  # 코드의 사전 등록은 여전히 좁은 쪽이고, 인자 없는 실행이 그것을 따른다.
  assert APPLIED_BIAS_GRID == "narrow"
  assert narrowFit["applied_grid"] == "narrow"
  assert wideFit["applied_grid"] == "wide"
  # 두 실행이 같은 OOF에서 같은 두 그리드를 fit한다 — 바뀐 것은 고른 쪽뿐이다.
  assert narrowFit["oof_base_total"] == pytest.approx(wideFit["oof_base_total"])
  assert narrowFit["grids"] == wideFit["grids"]
  # 그리고 적용값은 고른 그리드의 결과와 **같은 객체**에서 나와야 한다.
  assert narrow["model"]["calibration"]["applied"]["params"] == narrowFit["grids"]["narrow"]["params"]
  assert wide["model"]["calibration"]["applied"]["params"] == wideFit["grids"]["wide"]["params"]


def testWideGridShiftsTheSubmissionByExactlyTheGapBetweenTheTwoGrids(tmp_path):
  """두 그리드가 만든 제출물의 차이는 **결정론적**이다 (설계서 09 7.1절 게이트).

  보정은 설비용량 정규화 공간의 단일 가산이므로 차이가 `(b_wide − b_narrow) × 용량`이고,
  덜 움직인 칸은 상한에 부딪힌 칸뿐이다. 이 관계가 성립해야 두 제출의 Public 차이를
  "모델이 아니라 상수 하나의 효과"로 읽을 수 있다.
  """
  pytest.importorskip("lightgbm")
  inputs = makeInferenceInputs(tmp_path)
  narrowPaths = createCalibratedModelFiles(tmp_path)
  widePaths = createCalibratedModelFiles(tmp_path, biasGrid="wide")
  narrow = runPooledInference(tmp_path, narrowPaths, inputs, "submission_grid_narrow.csv")
  wide = runPooledInference(tmp_path, widePaths, inputs, "submission_grid_wide.csv")

  grids = json.loads(widePaths["metadata"].read_bytes().decode("utf-8"))
  grids = grids["model"]["calibration"]["fit"]["grids"]
  gap = grids["wide"]["params"]["b"] - grids["narrow"]["params"]["b"]
  # 확장 그리드는 좁은 그리드를 포함하므로 fit 데이터에서 뒤로 갈 수 없다.
  assert gap >= 0.0
  for target, capacity in CAPACITY_KWH.items():
    expected = (narrow[target] / capacity + gap).clip(0.0, 1.0) * capacity
    assert wide[target].to_numpy() == pytest.approx(expected.to_numpy(), abs=1e-6)


def testBiasGridRejectsCombinationsThatCannotApplyIt():
  """보정을 끈 실행에는 그리드가 없다. 조용히 무시하면 준 값이 반영됐다고 믿게 된다."""
  with pytest.raises(SystemExit) as excinfo:
    trainMain(["--model-type", "lgbm_pooled", "--calibration", "none", "--bias-grid", "wide"])
  assert excinfo.value.code == 2
  with pytest.raises(SystemExit) as excinfo:
    trainMain(["--model-type", "rf", "--bias-grid", "wide"])
  assert excinfo.value.code == 2
  # 등록되지 않은 그리드 이름은 argparse가 먼저 막는다.
  with pytest.raises(SystemExit):
    trainMain(["--model-type", "lgbm_pooled", "--calibration", "bias_metric", "--bias-grid", "wider"])
  # 기본값은 어느 조합에서도 통과한다 — 인자 없는 실행이 이전과 같아야 한다.
  assert trainMain(["--model-type", "lgbm_pooled", "--calibration", "bias_metric"]) == 0
  assert trainMain(["--model-type", "rf", "--bias-grid", "narrow"]) == 0


def testCalibrationRequiresThePooledModel():
  """RandomForest 경로에는 OOF 예측을 만드는 절차가 없다. 통과시키면 보정 없는 제출물이 나온다.

  **M5가 이 가드를 `cat_pooled`까지 넓혔다**(설계서 10 9.1절). 넓힌 것이지 없앤 것이
  아니라는 것 — 즉 `rf`가 여전히 거부된다는 것 — 이 이 테스트의 요점이다.
  """
  # 기본값이 rf이므로 --model-type 없는 실행도 거부돼야 한다.
  with pytest.raises(SystemExit) as excinfo:
    trainMain(["--calibration", "bias_metric"])
  assert excinfo.value.code == 2
  with pytest.raises(SystemExit) as excinfo:
    trainMain(["--model-type", "rf", "--calibration", "bias_metric"])
  assert excinfo.value.code == 2
  # 그리고 pooled 모델은 둘 다 통과한다.
  for modelType in POOLED_MODEL_TYPES:
    assert trainMain(["--model-type", modelType, "--calibration", "bias_metric"]) == 0
    assert trainMain(["--model-type", modelType, "--calibration", "none"]) == 0
  # 기본값(none)은 어느 모델에서도 통과한다.
  assert trainMain(["--model-type", "rf"]) == 0


def testCatPooledCalibrationActuallyRunsThePathTheWidenedGuardOpened(tmp_path):
  """가드를 넓혔으면 그 뒤 경로가 **실제로 도는지**까지 봐야 한다.

  argparse만 통과시키고 OOF 배관이 깨져 있으면, 통과한 명령이 보정 없는(또는 터지는)
  제출물을 내놓는다. `lgbm_pooled`가 지나던 절차를 `cat_pooled`도 그대로 지나는지
  metadata와 예측값 양쪽에서 확인한다.
  """
  pytest.importorskip("catboost")
  inputs = makeInferenceInputs(tmp_path)
  plainPaths = createCalibratedModelFiles(tmp_path, calibration="none", modelType="cat_pooled")
  calibratedPaths = createCalibratedModelFiles(tmp_path, modelType="cat_pooled")
  metadata = json.loads(calibratedPaths["metadata"].read_bytes().decode("utf-8"))
  fit = metadata["model"]["calibration"]["fit"]

  # `lgbm_pooled`와 같은 절차·같은 두 그리드다. 바뀐 것은 estimator 하나뿐이다.
  assert metadata["model"]["model_type"] == "CatBoostPooledBundle"
  assert fit["procedure"] == "inner_oof_blocks"
  assert set(fit["grids"]) == {"narrow", "wide"}
  assert fit["applied_grid"] == APPLIED_BIAS_GRID
  # 길이를 먼저 건다. 빈 리스트면 아래 all(...)이 무조건 참이라 아무것도 주장하지 않는다.
  assert len(fit["oof_blocks"]) == fit["blocks"] - 1
  assert all(block["overlap_rows"] == 0 for block in fit["oof_blocks"])

  # 그리고 기록된 `b`가 예측에 그대로 실린다 — 두 실행의 보정 전 예측은 같다.
  plain = runPooledInference(tmp_path, plainPaths, inputs, "submission_cat_none.csv")
  calibrated = runPooledInference(tmp_path, calibratedPaths, inputs, "submission_cat_bias.csv")
  bias = metadata["model"]["calibration"]["applied"]["params"]["b"]
  # **b가 0이면 아래 식이 `calibrated == plain`으로 붕괴해 보정에 대해 아무것도 말하지
  # 않는다.** 동점 시 `_argbest`는 0에 가장 가까운 b를 고르므로 이례적인 값도 아니다.
  assert bias != 0.0
  for target, capacity in CAPACITY_KWH.items():
    expected = (plain[target] / capacity + bias).clip(0.0, 1.0) * capacity
    assert calibrated[target].to_numpy() == pytest.approx(expected.to_numpy(), abs=1e-6)


def testInferenceWriterUsesValidatedCanonicalBytesForLedgerHash(tmp_path):
  sampleSubmission = makeSampleSubmission()
  submission = makeValidSubmission()
  outputPath = tmp_path / "submission.csv"

  artifact = write_submission_after_validation(
    submission,
    sampleSubmission,
    outputPath,
    encoding="utf-8-sig",
  )

  savedBytes = outputPath.read_bytes()
  assert savedBytes == artifact.csv_bytes
  assert artifact.sha256 == hashlib.sha256(savedBytes).hexdigest()
  assert artifact.ledger_sha256 == artifact.sha256
