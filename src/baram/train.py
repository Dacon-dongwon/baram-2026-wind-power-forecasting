"""BARAM train CLI 진입점."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from typing import NamedTuple

if __package__ in {None, ""}:
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from baram.baseline import BaselineFeatureSet
from baram.baseline import train_random_forest_baseline
from baram.calibration import APPLIED_BIAS_GRID
from baram.calibration import DEFAULT_OOF_BLOCKS
from baram.calibration import SUBMISSION_BIAS_GRIDS
from baram.calibration import fit_submission_calibration
from baram.feature_config import DEFAULT_FEATURE_SET, FEATURE_SETS, resolve_feature_set
from baram.feature_pipeline import build_train_features
from baram.features.turbine_metadata import load_turbine_locations
from baram.gbm import CATBOOST_RUN_PARAMS
from baram.gbm import LIGHTGBM_L1_MCS15_PARAMS
from baram.gbm import LIGHTGBM_L1_PARAMS
from baram.gbm import LIGHTGBM_PARAMS
from baram.gbm import CatBoostPooledBundle
from baram.gbm import PooledBundle
from baram.gbm import make_catboost
from baram.gbm import make_lightgbm
from baram.gbm import make_lightgbm_l1
from baram.gbm import make_lightgbm_l1_mcs15
from baram.gbm import train_pooled_bundle
from baram.registry import (
  append_run_registry_entry,
  build_model_artifact,
  build_run_registry_entry,
  build_training_data_profile,
  default_metadata_path,
  fingerprint_files,
  save_model_artifact,
)
from baram.reproducibility import BaselineRunConfig


# 학습 가능한 모델. 기본값을 바꾸지 않는 것이 계약이다 — 기존 실행 명령이 조용히
# 다른 모델을 학습하면 registry의 과거 행과 비교할 수 없다.
#
# **작업 모델과 CLI 기본값은 다른 값이다.** 저장소가 실제로 운영하는 조합은
# `lgbm_pooled`이지만 CLI 기본값은 `rf` 그대로다. `cat_pooled`를 더하는 것도 이 튜플에
# 항목을 하나 추가하는 것이지 기본값을 옮기는 것이 아니다 (설계서 10 9.1절).
MODEL_TYPE_RF = "rf"
MODEL_TYPE_LGBM_POOLED = "lgbm_pooled"
MODEL_TYPE_CAT_POOLED = "cat_pooled"
# M14의 `objective="l1"` 변형 (설계서 14). `lgbm_pooled`와 **다른 항목**으로 두는 것이
# 요점이다 — 같은 이름 아래 파라미터를 바꾸면 registry의 과거 행이 가리키는 모델이
# 조용히 달라지고, 노트북 16·19~22의 재현 게이트가 무엇을 재는지도 갈린다.
MODEL_TYPE_LGBM_POOLED_L1 = "lgbm_pooled_l1"
MODEL_TYPE_LGBM_POOLED_L1_MCS15 = "lgbm_pooled_l1_mcs15"
MODEL_TYPES = (
  MODEL_TYPE_RF, MODEL_TYPE_LGBM_POOLED, MODEL_TYPE_CAT_POOLED,
  MODEL_TYPE_LGBM_POOLED_L1, MODEL_TYPE_LGBM_POOLED_L1_MCS15,
)
DEFAULT_MODEL_TYPE = MODEL_TYPE_RF

class PooledModelBuilder(NamedTuple):
  """pooled 모델 하나를 짓는 데 필요한 것 전부.

  `run_params`까지 여기 들어 있는 것이 요점이다. 이 항목이 빠져 있으면
  `_build_run_config()`가 모델 이름을 다시 하나씩 비교하는 **두 번째 진리원**이 되고,
  표에 항목만 추가한 사람은 그 갈래를 잊는다. 그때 pooled 모델이 `else`로 떨어져
  RandomForest 하이퍼파라미터로 학습하면서 registry에는 그 RF 설정이 적히는데,
  `--n-estimators`가 CLI에서 막혀 있으므로 **사용자가 눈치챌 단서가 없다.**
  """

  make_estimator: object
  bundle_type: type
  # 오류 메시지가 가리킬 고정 하이퍼파라미터 상수의 이름.
  params_constant: str
  # `BaselineRunConfig.model_params`에 실을 값.
  run_params: dict


# pooled 경로를 지나는 모델. **가드를 모델 이름으로 하나씩 나열하지 않고 이 표로 가르는
# 이유**는 셋째 모델이 생길 때 한쪽만 고쳐질 자리를 없애기 위해서다. 보정 허용 여부,
# `--n-estimators`·`--n-jobs` 거부, `model_params`, 팩토리와 bundle 클래스가 **전부 이
# 표에서 파생된다.**
#
# 팩토리와 bundle 클래스가 한 항목에 묶여 있어야 registry의 `model_type`과 pickle 안의
# 모델이 갈리지 않는다 — 둘을 따로 고르게 두면 `cat`으로 학습하고 `PooledBundle`로
# 적는 조합이 만들어질 수 있다.
#
# `cat`이 `CATBOOST_PARAMS`가 아니라 `CATBOOST_RUN_PARAMS`를 싣는 것은 시드 키가 둘이
# 되는 것을 막기 위해서다 (`gbm.CATBOOST_RUN_PARAMS` 주석).
POOLED_MODEL_BUILDERS = {
  MODEL_TYPE_LGBM_POOLED: PooledModelBuilder(
    make_lightgbm, PooledBundle, "LIGHTGBM_PARAMS", LIGHTGBM_PARAMS
  ),
  MODEL_TYPE_CAT_POOLED: PooledModelBuilder(
    make_catboost, CatBoostPooledBundle, "CATBOOST_PARAMS", CATBOOST_RUN_PARAMS
  ),
  # bundle 클래스는 `PooledBundle` 그대로다 — 안에 든 것이 `LGBMRegressor`이므로
  # `inference._predict_with_bundle()`의 분기가 `lgbm_pooled`와 같은 경로를 탄다.
  # 갈리는 것은 estimator 팩토리와 registry에 적히는 `model_type`뿐이다.
  MODEL_TYPE_LGBM_POOLED_L1: PooledModelBuilder(
    make_lightgbm_l1, PooledBundle, "LIGHTGBM_L1_PARAMS", LIGHTGBM_L1_PARAMS
  ),
  MODEL_TYPE_LGBM_POOLED_L1_MCS15: PooledModelBuilder(
    make_lightgbm_l1_mcs15, PooledBundle, "LIGHTGBM_L1_MCS15_PARAMS",
    LIGHTGBM_L1_MCS15_PARAMS
  ),
}
POOLED_MODEL_TYPES = tuple(POOLED_MODEL_BUILDERS)

# 적용 가능한 보정. 기본값이 `none`인 것도 같은 이유의 계약이다 — 보정은 예측값을
# 실제로 옮기므로, 켜지 않은 실행이 조용히 켜지면 registry의 과거 행과 비교할 수 없다.
CALIBRATION_NONE = "none"
CALIBRATION_BIAS_METRIC = "bias_metric"
CALIBRATIONS = (CALIBRATION_NONE, CALIBRATION_BIAS_METRIC)
DEFAULT_CALIBRATION = CALIBRATION_NONE

# 적용할 보정 그리드. 기본값은 `calibration.APPLIED_BIAS_GRID`(= `narrow`)를 **그대로
# 빌려온다** — 여기에 문자열을 다시 적으면 두 값이 갈릴 수 있고, 그 순간 CLI가 코드의
# 사전 등록과 다른 그리드를 적용하게 된다.
#
# M9는 이 플래그를 **일부러 넣지 않았다**(설계서 07 7절 7번). CLI에 그리드 선택이
# 없으면 "fold 성적을 보고 그리드를 넓혀 제출하는 것"이 코드 수준에서 불가능하기
# 때문이다. 그 판정(`narrow` 유지, 설계서 07 12절)은 지금도 그대로다 —
# **이 플래그는 판정을 바꾸지 않는다.** `APPLIED_BIAS_GRID` 상수를 덮지 않고
# `fit_submission_calibration(applied_grid=...)`에만 실리며, 존재 이유는 설계서 09의
# 전이율 측정(M10)이다. `wide`로 만든 제출물은 **최종 채점 후보가 아니다.**
DEFAULT_BIAS_GRID = APPLIED_BIAS_GRID

# RandomForest 전용 인자의 기본값. CLI 기본값을 None으로 두고 여기서 채우는 이유는
# "사용자가 지정했는가"를 구분하기 위해서다 — pooled 모델은 하이퍼파라미터가 고정이라
# (노트북 15 Decision Box ㉔) 이 인자들을 받으면 조용히 무시하는 대신 실패시킨다.
DEFAULT_N_ESTIMATORS = 120
DEFAULT_N_JOBS = -1


def build_parser():
  parser = argparse.ArgumentParser(description="BARAM baseline train entry point")
  parser.add_argument("--run", action="store_true", help="실제 학습을 실행합니다.")
  parser.add_argument("--train-labels", type=Path, help="train_labels.csv 경로")
  parser.add_argument("--ldaps-train", type=Path, help="학습 LDAPS CSV 경로")
  parser.add_argument("--gfs-train", type=Path, help="학습 GFS CSV 경로")
  parser.add_argument("--model-output", type=Path, help="명시적으로 저장할 model bundle 경로")
  parser.add_argument("--metadata-output", type=Path, help="model metadata JSON sidecar 경로")
  parser.add_argument("--registry-output", type=Path, help="model run을 누적할 CSV registry 경로")
  parser.add_argument("--data-manifest", type=Path, help="공식 데이터 MANIFEST.md 경로")
  parser.add_argument("--git-commit", help="코드 버전 commit SHA. 생략 시 현재 Git HEAD를 사용합니다.")
  parser.add_argument("--experiment-id", default="baseline_rf", help="run registry 실험 식별자")
  parser.add_argument(
    "--feature-set",
    choices=sorted(FEATURE_SETS),
    help=f"사용할 피처셋 프리셋 이름 (기본값 {DEFAULT_FEATURE_SET})",
  )
  parser.add_argument(
    "--feature-set-config",
    type=Path,
    help="프리셋을 상속해 일부만 덮어쓰는 YAML 경로. --feature-set과 동시 지정 불가",
  )
  parser.add_argument(
    "--info-xlsx",
    type=Path,
    help="공식 info.xlsx 경로. 공간 pooling을 쓰는 피처셋이면 필수입니다",
  )
  parser.add_argument(
    "--model-type",
    choices=sorted(MODEL_TYPES),
    default=DEFAULT_MODEL_TYPE,
    help=(
      f"학습할 모델 (기본값 {DEFAULT_MODEL_TYPE}). "
      f"{'와 '.join(POOLED_MODEL_TYPES)}는 설계서 04 M3의 pooled GBM이며 "
      "세 그룹을 한 모델로 학습합니다"
    ),
  )
  parser.add_argument(
    "--calibration",
    choices=sorted(CALIBRATIONS),
    default=DEFAULT_CALIBRATION,
    help=(
      f"제출 예측에 적용할 보정 (기본값 {DEFAULT_CALIBRATION}). "
      f"bias_metric은 학습 창 내부 {DEFAULT_OOF_BLOCKS}블록 OOF에서만 fit하며 "
      f"pooled 모델({', '.join(POOLED_MODEL_TYPES)})에서만 지정할 수 있습니다"
    ),
  )
  parser.add_argument(
    "--bias-grid",
    choices=sorted(SUBMISSION_BIAS_GRIDS),
    default=DEFAULT_BIAS_GRID,
    help=(
      f"적용할 보정 그리드 (기본값 {DEFAULT_BIAS_GRID}). "
      "두 그리드는 어느 쪽을 골라도 둘 다 fit되어 metadata에 기록되며 "
      "이 인자는 적용할 쪽만 고릅니다. "
      "wide는 설계서 07 12절에서 fold 판정에 떨어진 그리드이고 이 플래그는 그 판정을 "
      "바꾸지 않습니다. 설계서 09의 전이율 측정용이며 wide로 만든 제출물은 "
      "최종 채점 후보가 아닙니다"
    ),
  )
  parser.add_argument("--created-at-kst", help="재현용 KST 실행 시각. 기본값은 현재 시각입니다.")
  parser.add_argument("--seed", type=int, default=42, help="모델 random_state")
  parser.add_argument(
    "--n-estimators",
    type=int,
    help="RandomForest tree 개수 (기본값 120). pooled 모델에서는 지정할 수 없습니다",
  )
  parser.add_argument(
    "--n-jobs",
    type=int,
    help="RandomForest n_jobs (기본값 -1). pooled 모델에서는 지정할 수 없습니다",
  )
  parser.add_argument("--split-name", help="local validation split 이름")
  parser.add_argument("--train-start-kst", help="local validation 학습 시작 시각")
  parser.add_argument("--train-end-kst", help="local validation 학습 종료 시각")
  parser.add_argument("--validation-start-kst", help="local validation 시작 시각")
  parser.add_argument("--validation-end-kst", help="local validation 종료 시각")
  parser.add_argument("--total-score", type=float, help="local total score")
  parser.add_argument("--one-minus-nmae", type=float, help="local 1-NMAE")
  parser.add_argument("--ficr", type=float, help="local FICR")
  return parser


def _require_model_options(parser, args):
  """모델 종류와 하이퍼파라미터 인자의 조합을 검사한다.

  pooled 모델의 하이퍼파라미터는 `gbm.LIGHTGBM_PARAMS`·`gbm.CATBOOST_PARAMS`에 고정돼
  있다. fold 성적을 보고 조정하면 그 fold가 검증셋이 아니라 학습셋이 되기 때문이다
  (노트북 15 ㉔). CLI에서 조용히 무시하면 사용자는 자기가 준 값이 반영됐다고 믿는다 —
  그래서 막는다. **앙상블을 이유로도 튜닝하지 않는다**(설계서 10 2.1절).
  """
  # 보정을 끈 실행에는 그리드가 없다. 조용히 무시하면 사용자는 자기가 준 값이 반영됐다고
  # 믿는다 — `--n-estimators`를 lgbm_pooled에서 막는 것과 같은 이유다.
  if args.calibration == CALIBRATION_NONE and args.bias_grid != DEFAULT_BIAS_GRID:
    parser.error(
      f"--bias-grid {args.bias_grid}는 --calibration {CALIBRATION_NONE}에서 쓸 수 없습니다. "
      f"보정을 끄면 적용할 그리드도 없습니다"
    )
  if args.model_type not in POOLED_MODEL_BUILDERS:
    # 보정의 OOF 예측은 `gbm.run_window_pooled()`가 만든다. RandomForest 경로에 그
    # 절차가 없는데 인자만 받아 두면, 통과한 명령이 보정 없는 제출물을 내놓는다.
    # **`cat_pooled`는 그 절차를 지나므로 여기서 거부되지 않는다** — 가드가 넓어진
    # 것이지 사라진 것이 아니고, `rf`는 여전히 걸린다(설계서 10 9.1절).
    if args.calibration != CALIBRATION_NONE:
      parser.error(
        f"--calibration {args.calibration}는 --model-type "
        f"{', '.join(POOLED_MODEL_TYPES)}에서만 쓸 수 있습니다 "
        f"(받은 model-type: {args.model_type})"
      )
    return
  supplied = [
    name
    for name, value in (("--n-estimators", args.n_estimators), ("--n-jobs", args.n_jobs))
    if value is not None
  ]
  if supplied:
    parser.error(
      f"{args.model_type}의 하이퍼파라미터는 "
      f"gbm.{POOLED_MODEL_BUILDERS[args.model_type].params_constant}에 고정돼 있습니다. "
      f"지정할 수 없는 인자: {', '.join(supplied)}"
    )


def _require_paths(parser, args):
  required = [
    "train_labels",
    "ldaps_train",
    "gfs_train",
    "model_output",
    "registry_output",
    "data_manifest",
  ]
  missing = [name for name in required if getattr(args, name) is None]
  if missing:
    parser.error(f"--run requires: {', '.join('--' + name.replace('_', '-') for name in missing)}")


def _resolve_git_commit(explicit_commit):
  if explicit_commit is not None and explicit_commit.strip():
    return explicit_commit.strip()
  project_root = Path(__file__).resolve().parents[2]
  completed = subprocess.run(
    ["git", "rev-parse", "HEAD"],
    cwd=project_root,
    text=True,
    capture_output=True,
    check=False,
  )
  if completed.returncode != 0 or not completed.stdout.strip():
    raise ValueError("현재 Git commit을 확인할 수 없습니다. --git-commit을 지정하세요")
  return completed.stdout.strip()


def _validate_output_paths(args):
  metadata_output = args.metadata_output or default_metadata_path(args.model_output)
  destinations = {
    "model_output": Path(args.model_output).resolve(),
    "metadata_output": Path(metadata_output).resolve(),
    "registry_output": Path(args.registry_output).resolve(),
  }
  if len(set(destinations.values())) != len(destinations):
    raise ValueError(f"train artifact 경로는 서로 달라야 합니다: {destinations}")
  return metadata_output


def _build_validation_record(args):
  score_values = [args.total_score, args.one_minus_nmae, args.ficr]
  if any(value is not None for value in score_values) and not all(value is not None for value in score_values):
    raise ValueError("local score는 --total-score, --one-minus-nmae, --ficr를 모두 지정해야 합니다")
  fields = {
    "split_name": args.split_name,
    "train_start_kst": args.train_start_kst,
    "train_end_kst": args.train_end_kst,
    "validation_start_kst": args.validation_start_kst,
    "validation_end_kst": args.validation_end_kst,
    "total_score": args.total_score,
    "one_minus_nmae": args.one_minus_nmae,
    "ficr": args.ficr,
  }
  record = {key: value for key, value in fields.items() if value is not None}
  return record or None


def resolve_training_feature_set(args):
  """CLI 인자에서 피처셋을 확정하고, 공간 프리셋이면 터빈 좌표를 함께 읽는다."""
  resolved = resolve_feature_set(
    name=getattr(args, "feature_set", None),
    config_path=getattr(args, "feature_set_config", None),
  )
  turbine_locations = None
  if resolved.config.uses_spatial:
    info_path = getattr(args, "info_xlsx", None)
    if info_path is None:
      raise ValueError(
        f"{resolved.config.name}은 공간 pooling을 사용하므로 --info-xlsx가 필요합니다"
      )
    turbine_locations = load_turbine_locations(info_path)
  return resolved, turbine_locations


def _build_run_config(args):
  """모델 종류에 맞는 `model_params`로 run config를 만든다.

  `model_params`는 `config_sha256`에 들어가고 그 해시가 `run_id`에 들어간다. 그래서
  pooled 실행에 RandomForest 인자를 적어 두면 registry가 실제로 돌린 것과 다른 설정을
  가리키게 된다.

  **모델 이름을 여기서 다시 비교하지 않는다.** `POOLED_MODEL_BUILDERS`에서 꺼내야
  표에 항목을 추가한 사람이 이 갈래를 잊어도 pooled 모델이 RandomForest 기본값으로
  떨어지지 않는다 (`PooledModelBuilder` docstring).
  """
  builder = POOLED_MODEL_BUILDERS.get(args.model_type)
  if builder is not None:
    # 고정 하이퍼파라미터를 그대로 싣는다. `effective_model_params()`가 `random_state`를
    # `--seed`로 덮으므로 seed만 CLI에서 움직인다.
    model_params = dict(builder.run_params)
  else:
    model_params = {
      "n_estimators": DEFAULT_N_ESTIMATORS if args.n_estimators is None else args.n_estimators,
      "n_jobs": DEFAULT_N_JOBS if args.n_jobs is None else args.n_jobs,
    }
  return BaselineRunConfig(
    experiment_id=args.experiment_id,
    seed=args.seed,
    model_params=model_params,
  )


def _time_normalized(frame, column):
  """시간 컬럼만 datetime으로 바꾼 **사본**을 돌려준다.

  CSV에서 읽은 프레임은 시간이 문자열이라 `folds.label_mask()`·`folds.weather_slice()`의
  `pd.Timestamp` 비교가 성립하지 않는다. 그런데 같은 프레임이 data profile과 feature
  build에도 들어가므로 제자리에서 바꾸면 보정을 켠 실행과 끄고 돌린 실행의 metadata가
  갈릴 수 있다. 사본으로 가르면 `--calibration none`이 기존 경로와 **같은 입력**을 지난다.
  """
  return frame.assign(**{column: pd.to_datetime(frame[column])})


def _fit_submission_calibration_from_args(args, feature_set, turbine_locations, make_estimator, frames):
  """CLI 인자에서 보정을 fit한다. `--calibration none`이면 아무것도 하지 않는다.

  학습 창은 **라벨 프레임의 시간 범위 그대로**다. 모델이 그 전 구간으로 학습하므로
  (`train_pooled_bundle()`은 행을 고르지 않는다) OOF 창도 같아야 "학습 창 내부에서만
  fit했다"가 성립한다. 창을 상수로 적어 두면 라벨 파일이 바뀔 때 조용히 어긋난다.

  `--bias-grid`는 **적용할 그리드만** 고른다. 두 그리드는 어느 쪽을 골라도 둘 다 fit되어
  metadata에 남으므로(설계서 07 1절이 그 기록으로 쓴 자리다), 이 인자를 바꿔도 재는
  대상은 그대로이고 바뀌는 것은 예측에 실제로 실리는 `b` 하나다.
  """
  if args.calibration == CALIBRATION_NONE:
    return None
  labels = _time_normalized(frames["train_labels"], "kst_dtm")
  times = labels["kst_dtm"]
  return fit_submission_calibration(
    feature_set,
    labels=labels,
    ldaps=_time_normalized(frames["ldaps_train"], "forecast_kst_dtm"),
    gfs=_time_normalized(frames["gfs_train"], "forecast_kst_dtm"),
    turbine_locations=turbine_locations,
    train_bounds=(times.min(), times.max()),
    name=args.calibration,
    applied_grid=args.bias_grid,
    make_estimator=make_estimator,
    window_label="submission",
  )


def _describe_calibration(record):
  """실행 로그 한 줄. 적용한 파라미터와 **그리드에 잘렸는지**를 함께 찍는다."""
  if record is None:
    return f"calibration={CALIBRATION_NONE}"
  applied = record["applied"]
  fit = record["fit"]
  grid = fit["grids"][fit["applied_grid"]]
  params = " ".join(f"{key}={value:+.6f}" for key, value in applied["params"].items())
  clipped = " ".join(
    f"{name}{'(clipped)' if entry['clipped'] else ''}={entry['params']['b']:+.6f}"
    for name, entry in sorted(fit["grids"].items())
  )
  return (
    f"calibration={applied['name']} {params} grid={fit['applied_grid']} "
    f"clipped={grid['clipped']} | {clipped}"
  )


def run_train(args):
  metadata_output = _validate_output_paths(args)
  resolved_feature_set, turbine_locations = resolve_training_feature_set(args)
  train_labels = pd.read_csv(args.train_labels, encoding="utf-8-sig")
  ldaps_train = pd.read_csv(args.ldaps_train, encoding="utf-8-sig")
  gfs_train = pd.read_csv(args.gfs_train, encoding="utf-8-sig")

  build = build_train_features(
    resolved_feature_set.config,
    time_index=train_labels["kst_dtm"],
    ldaps=ldaps_train,
    gfs=gfs_train,
    turbine_locations=turbine_locations,
  )
  train_features = BaselineFeatureSet(
    frame=train_labels.reset_index(drop=True),
    X=build.matrix,
    weather=pd.DataFrame(),
  )
  config = _build_run_config(args)
  calibration_record = None
  if args.model_type in POOLED_MODEL_BUILDERS:
    # 팩토리와 bundle 클래스를 **한 곳에서 함께** 꺼낸다. 따로 고르면 `cat`으로 학습하고
    # `PooledBundle`로 적는 조합이 만들어질 수 있다.
    builder = POOLED_MODEL_BUILDERS[args.model_type]
    make_model, bundle_type = builder.make_estimator, builder.bundle_type
    params = config.effective_model_params()
    # `make_catboost()`도 `random_state`를 받는다 — 두 팩토리를 같은 인자로 부를 수
    # 있어야 이 갈래가 모델 종류를 더 알 필요가 없다 (`gbm.make_catboost` docstring).
    make_estimator = lambda: make_model(**params)
    # 보정을 먼저 fit한다. OOF 학습이 실패하면 모델 artifact를 만들기 전에 멈추는 편이
    # 낫다 — 저장된 뒤에 터지면 보정 없는 bundle이 registry에 남는다.
    calibration_record = _fit_submission_calibration_from_args(
      args,
      resolved_feature_set.config,
      turbine_locations,
      make_estimator,
      {"train_labels": train_labels, "ldaps_train": ldaps_train, "gfs_train": gfs_train},
    )
    bundle = train_pooled_bundle(
      train_features.X,
      train_features.frame,
      target_feature_columns=build.target_feature_columns,
      make_estimator=make_estimator,
      spatial_poolers=build.spatial_poolers,
      calibration=calibration_record,
      bundle_type=bundle_type,
    )
  else:
    bundle = train_random_forest_baseline(
      train_features.X,
      train_features.frame,
      model_params=config.effective_model_params(),
      target_feature_columns=build.target_feature_columns,
      spatial_poolers=build.spatial_poolers,
    )
  data_profile = build_training_data_profile(
    train_labels=train_labels,
    ldaps_train=ldaps_train,
    gfs_train=gfs_train,
    train_features=train_features,
    feature_set=resolved_feature_set.config,
  )
  input_files = fingerprint_files(
    {
      "train_labels": args.train_labels,
      "ldaps_train": args.ldaps_train,
      "gfs_train": args.gfs_train,
    }
  )
  data_manifest_sha256 = hashlib.sha256(Path(args.data_manifest).read_bytes()).hexdigest()
  artifact = build_model_artifact(
    bundle=bundle,
    config=config,
    data_profile=data_profile,
    git_commit=_resolve_git_commit(args.git_commit),
    data_manifest_sha256=data_manifest_sha256,
    input_files=input_files,
    created_at_kst=args.created_at_kst,
    validation=_build_validation_record(args),
    feature_set=resolved_feature_set,
    feature_pipeline=build,
  )
  saved = save_model_artifact(
    artifact,
    args.model_output,
    metadata_path=metadata_output,
  )
  entry = build_run_registry_entry(
    artifact=artifact,
    model_path=saved.model_path,
    metadata_path=saved.metadata_path,
  )
  try:
    append_run_registry_entry(args.registry_output, entry)
  except Exception:
    saved.model_path.unlink(missing_ok=True)
    saved.metadata_path.unlink(missing_ok=True)
    raise

  print(f"saved_model={saved.model_path}")
  print(f"saved_metadata={saved.metadata_path}")
  print(f"run_registry={args.registry_output}")
  print(f"run_id={artifact.metadata['run_id']}")
  print(_describe_calibration(calibration_record))
  return artifact


def main(argv=None):
  parser = build_parser()
  args = parser.parse_args(argv)
  # 모델 인자 검사는 --run 앞에 둔다. dry-run으로 명령을 점검하는 것이 이 CLI의 용법이라
  # 잘못된 조합은 그때 드러나야 한다.
  _require_model_options(parser, args)
  if not args.run:
    print("BARAM train dry-run: no model file or outputs will be created.")
    return 0
  _require_paths(parser, args)
  run_train(args)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
