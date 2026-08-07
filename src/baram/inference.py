"""BARAM inference CLI 진입점."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from baram.baseline import build_submission
from baram.baseline import predict_random_forest_baseline
from baram.calibration import apply_calibration
from baram.calibration import calibration_from_dict
from baram.feature_pipeline import build_test_features
from baram.gbm import PooledBundle
from baram.gbm import predict_pooled_bundle
from baram.registry import default_metadata_path
from baram.registry import feature_set_from_metadata
from baram.registry import load_registered_model_artifact
from baram.registry import update_run_registry_submission
from baram.validation import build_validated_submission_artifact


def write_submission_after_validation(submission, sample_submission, output_path, encoding="utf-8-sig"):
  """validator 통과 후 canonical bytes만 저장한다."""
  artifact = build_validated_submission_artifact(
    submission,
    sample_submission,
    encoding=encoding,
  )
  destination = Path(output_path)
  destination.parent.mkdir(parents=True, exist_ok=True)
  destination.write_bytes(artifact.csv_bytes)
  return artifact


def build_parser():
  parser = argparse.ArgumentParser(description="BARAM baseline inference entry point")
  parser.add_argument("--run", action="store_true", help="실제 inference를 실행합니다.")
  parser.add_argument("--model-input", type=Path, help="train CLI가 저장한 model bundle 경로")
  parser.add_argument("--model-metadata", type=Path, help="train CLI가 저장한 model metadata sidecar 경로")
  parser.add_argument("--run-registry", type=Path, help="model run과 submission hash를 연결할 CSV registry")
  parser.add_argument("--sample-submission", type=Path, help="공식 sample_submission.csv 경로")
  parser.add_argument("--ldaps-test", type=Path, help="평가 LDAPS CSV 경로")
  parser.add_argument("--gfs-test", type=Path, help="평가 GFS CSV 경로")
  parser.add_argument("--submission-output", type=Path, help="검증 통과 후 저장할 제출 CSV 경로")
  parser.add_argument(
    "--info-xlsx",
    type=Path,
    help="공식 info.xlsx 경로. 공간 pooler는 model bundle에서 복원하므로 보통 필요하지 않습니다",
  )
  parser.add_argument(
    "--encoding",
    choices=["utf-8", "utf-8-sig"],
    default="utf-8-sig",
    help="제출 CSV 저장 인코딩",
  )
  return parser


def _require_paths(parser, args):
  required = ["model_input", "run_registry", "sample_submission", "ldaps_test", "gfs_test"]
  missing = [name for name in required if getattr(args, name) is None]
  if missing:
    parser.error(f"--run requires: {', '.join('--' + name.replace('_', '-') for name in missing)}")


def _validate_output_paths(args):
  if args.submission_output is None:
    return
  metadata_path = args.model_metadata or default_metadata_path(args.model_input)
  protected_paths = {
    "model_input": Path(args.model_input).resolve(),
    "model_metadata": Path(metadata_path).resolve(),
    "run_registry": Path(args.run_registry).resolve(),
    "sample_submission": Path(args.sample_submission).resolve(),
    "ldaps_test": Path(args.ldaps_test).resolve(),
    "gfs_test": Path(args.gfs_test).resolve(),
  }
  submission_output = Path(args.submission_output).resolve()
  collisions = [name for name, path in protected_paths.items() if path == submission_output]
  if collisions:
    raise ValueError(f"submission output이 입력/registry 경로와 충돌합니다: {collisions}")


def _predict_with_bundle(bundle, inference_matrix):
  """bundle 종류에 맞는 예측 경로를 고른다.

  **모델 종류를 CLI 인자로 받지 않는다.** metadata에 적힌 것과 pickle에 담긴 것이
  갈릴 수 있는 자리를 만들지 않기 위해서다 — 무엇으로 예측할지는 bundle 자신이 안다.

  `CatBoostPooledBundle`은 `PooledBundle`의 하위 클래스이므로 **여기에 갈래를 더하지
  않는다.** `predict_pooled_bundle()`이 두 bundle에 대해 글자 그대로 같은 계산이라,
  갈래를 나누면 같아야 할 둘이 갈라질 자리만 생긴다. `train_pooled_bundle()`은
  `PooledBundle`의 하위 클래스가 아닌 `bundle_type`을 거부해서 pooled bundle이 이
  `isinstance`를 빠져나가 RandomForest 경로로 떨어지는 것을 학습 시점에 막는다.
  """
  if isinstance(bundle, PooledBundle):
    return predict_pooled_bundle(bundle, inference_matrix)
  return predict_random_forest_baseline(bundle, inference_matrix)


def _calibration_from_metadata(metadata):
  """metadata에 적힌 보정을 되세운다. 기록이 없으면 `None`이다.

  **보정 종류도 CLI 인자로 받지 않는다** — 모델 종류와 같은 이유다. 어떤 보정을
  적용할지는 학습이 정했고 그 결정은 sidecar에 적혀 있다. 여기서 다시 물으면
  학습이 fit한 것과 다른 값을 적용할 자리가 생긴다.

  metadata를 신뢰할 수 있는 것은 `registry.load_registered_model_artifact()`가
  registry hash로 sidecar를 검증하고 **pickle에 담긴 기록과 대조**한 뒤이기 때문이다.
  schema 1.1 이하의 sidecar에는 이 블록이 없고, 그 세대에는 보정 배관 자체가 없었다.
  """
  record = (metadata.get("model") or {}).get("calibration")
  if not record:
    return None
  return calibration_from_dict(record["applied"])


def run_inference(args):
  _validate_output_paths(args)
  bundle, metadata = load_registered_model_artifact(
    args.model_input,
    args.model_metadata,
    args.run_registry,
  )
  sample_submission = pd.read_csv(args.sample_submission, encoding="utf-8-sig")
  ldaps_test = pd.read_csv(args.ldaps_test, encoding="utf-8-sig")
  gfs_test = pd.read_csv(args.gfs_test, encoding="utf-8-sig")

  # 피처셋은 수동 인자가 아니라 metadata에서 복원한다. train/inference 불일치는
  # 조용히 지나가면 안 되는 사고이므로 컬럼 대조에서 즉시 실패시킨다.
  feature_set = feature_set_from_metadata(metadata)
  inference_matrix = build_test_features(
    feature_set,
    time_index=sample_submission["forecast_kst_dtm"],
    ldaps=ldaps_test,
    gfs=gfs_test,
    spatial_poolers=getattr(bundle, "spatial_poolers", None),
  )
  expected_feature_columns = list(metadata["model"]["feature_columns"])
  if list(inference_matrix.columns) != expected_feature_columns:
    raise ValueError(
      f"inference feature 순서가 model metadata와 일치하지 않습니다 "
      f"(피처셋={feature_set.name})"
    )
  predictions = _predict_with_bundle(bundle, inference_matrix)
  calibration = _calibration_from_metadata(metadata)
  if calibration is not None:
    predictions = apply_calibration(predictions, calibration)
  submission = build_submission(sample_submission, predictions)
  artifact = build_validated_submission_artifact(
    submission,
    sample_submission,
    encoding=args.encoding,
  )
  if args.submission_output is not None:
    destination = Path(args.submission_output)
    if destination.exists():
      raise FileExistsError(f"기존 submission을 덮어쓸 수 없습니다: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(artifact.csv_bytes)
    try:
      update_run_registry_submission(
        args.run_registry,
        run_id=metadata["run_id"],
        submission_filename=destination.as_posix(),
        submission_sha256=artifact.sha256,
        submission_rows=artifact.report.row_count,
        submission_encoding=artifact.encoding,
      )
    except Exception:
      destination.unlink(missing_ok=True)
      raise
    print(f"saved_submission={destination}")
  else:
    print("submission_output=not_requested")
  print(f"submission_sha256={artifact.sha256}")
  print(f"calibration={'none' if calibration is None else calibration.describe()}")
  return artifact


def main(argv=None):
  parser = build_parser()
  args = parser.parse_args(argv)
  if not args.run:
    print("BARAM inference dry-run: no submission CSV or outputs will be created.")
    return 0
  _require_paths(parser, args)
  run_inference(args)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
