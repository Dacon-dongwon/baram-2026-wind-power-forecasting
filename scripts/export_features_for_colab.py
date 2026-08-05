"""Colab 연산에 필요한 **파생 피처만** parquet으로 내보낸다.

Colab VM은 로컬 디스크를 볼 수 없으므로 학습 데이터를 어떻게든 보내야 한다. 그런데
공식 원자료 325MB를 드라이브에 올리는 것은 용량·보안 양쪽에서 비용이 크고, `AGENTS.md`의
"원자료는 대회 참여 목적으로만 로컬에 둔다"와도 어긋난다.

그래서 **전처리와 피처 조립은 로컬 22코어에서 끝내고, 학습이 실제로 먹는 행렬만** 내보낸다.
격자 원본(수백만 행의 시각×좌표 격자)은 집계 단계에서 사라지므로 반출물은 원자료보다
크게 작아진다. 줄어든 배수는 실행 끝에 보고한다 — 이 전략이 성립하는지의 판정 근거다.

**반출물에는 원자료 격자 컬럼이 없어야 한다.** 조립이 끝난 뒤 컬럼 화이트리스트를
검사하고, 어긋나면 파일을 쓰지 않고 멈춘다.

사용법:

    python scripts/export_features_for_colab.py --feature-set official_mean
    python scripts/export_features_for_colab.py --feature-set spatial_idw2_all_group --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parent))
from hybrid_runtime import resolveDataDir, resolveProjectRoot  # noqa: E402


def _importBaram(projectRoot):
  """`src`를 경로에 넣고 baram 심볼을 가져온다. import 시점이 경로 설정 뒤여야 한다."""
  srcPath = str(projectRoot / "src")
  if srcPath not in sys.path:
    sys.path.insert(0, srcPath)
  from baram.feature_config import resolve_feature_set
  from baram.feature_pipeline import build_feature_pipeline
  from baram.features.turbine_metadata import load_turbine_locations
  from baram.metrics import TARGET_COLS

  return resolve_feature_set, build_feature_pipeline, load_turbine_locations, TARGET_COLS


def formatBytes(size):
  """사람이 읽는 크기. 반출 효과를 눈으로 보는 것이 이 스크립트의 목적 중 하나다."""
  for unit in ("B", "KB", "MB", "GB"):
    if size < 1024 or unit == "GB":
      return f"{size:,.1f}{unit}"
    size /= 1024
  return f"{size:,.1f}GB"


def sha256Of(path):
  digest = hashlib.sha256()
  with open(path, "rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def directorySize(path):
  """디렉터리 아래 파일 크기 합. 원자료 대비 배수를 내는 데 쓴다."""
  path = Path(path)
  if not path.exists():
    return 0
  return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def loadRawFrames(dataDir):
  """공식 CSV 6종을 읽는다. 여기가 이 스크립트에서 가장 오래 걸리는 구간이다."""
  dataDir = Path(dataDir)
  paths = {
    "train_labels": dataDir / "train" / "train_labels.csv",
    "ldaps_train": dataDir / "train" / "ldaps_train.csv",
    "gfs_train": dataDir / "train" / "gfs_train.csv",
    "ldaps_test": dataDir / "test" / "ldaps_test.csv",
    "gfs_test": dataDir / "test" / "gfs_test.csv",
    "sample_submission": dataDir / "sample_submission.csv",
  }
  missing = [str(path) for path in paths.values() if not path.is_file()]
  if missing:
    raise FileNotFoundError("공식 원자료를 찾지 못했습니다: " + ", ".join(missing))

  frames = {}
  for name, path in paths.items():
    started = time.perf_counter()
    frames[name] = pd.read_csv(path, encoding="utf-8-sig")
    elapsed = time.perf_counter() - started
    print(f"  읽음 {name:<18} {formatBytes(path.stat().st_size):>10}  {elapsed:5.1f}s")
  return frames


def assertNoRawColumns(matrix, allowedColumns, label):
  """화이트리스트 밖 컬럼이 있으면 멈춘다 — 원자료가 딸려 나가는 것을 막는 마지막 문이다."""
  leaked = [column for column in matrix.columns if column not in allowedColumns]
  if leaked:
    raise RuntimeError(
      f"{label} 반출물에 허용되지 않은 컬럼이 {len(leaked)}개 있습니다: "
      f"{leaked[:10]}{' …' if len(leaked) > 10 else ''}. "
      "파생 피처와 target만 내보내야 합니다"
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--feature-set", required=True, help="등록된 피처셋 이름")
  parser.add_argument("--data-dir", type=Path, help="공식 원자료 디렉터리 (생략 시 자동 탐색)")
  parser.add_argument("--output-dir", type=Path, help="반출 경로 (생략 시 data/interim/colab)")
  parser.add_argument(
    "--dry-run",
    action="store_true",
    help="조립과 검사까지만 하고 파일을 쓰지 않는다",
  )
  arguments = parser.parse_args()

  projectRoot = resolveProjectRoot()
  resolveFeatureSet, buildFeaturePipeline, loadTurbineLocations, targetCols = _importBaram(projectRoot)

  dataDir = arguments.data_dir or resolveDataDir(projectRoot, runtime="local")
  if dataDir is None:
    raise SystemExit("공식 원자료를 찾지 못했습니다 — --data-dir로 직접 지정하세요")
  outputDir = arguments.output_dir or projectRoot / "data" / "interim" / "colab" / arguments.feature_set

  resolved = resolveFeatureSet(name=arguments.feature_set)
  config = resolved.config
  print(f"피처셋 : {config.name} (sha256={resolved.sha256[:12]}…)")
  print(f"원자료 : {dataDir}")
  print(f"반출처 : {outputDir}{' [dry-run]' if arguments.dry_run else ''}\n")

  print("원자료 읽는 중 —")
  frames = loadRawFrames(dataDir)
  rawSize = directorySize(dataDir)

  turbineLocations = None
  if config.uses_spatial:
    infoPath = Path(dataDir) / "info.xlsx"
    if not infoPath.is_file():
      raise SystemExit(f"{config.name}은 공간 pooling을 쓰므로 info.xlsx가 필요합니다: {infoPath}")
    turbineLocations = loadTurbineLocations(infoPath)

  print("\n피처 조립 중 —")
  started = time.perf_counter()
  pipeline = buildFeaturePipeline(
    config,
    train_time_index=pd.to_datetime(frames["train_labels"]["kst_dtm"]),
    test_time_index=pd.to_datetime(frames["sample_submission"]["forecast_kst_dtm"]),
    train_ldaps=frames["ldaps_train"].assign(
      forecast_kst_dtm=pd.to_datetime(frames["ldaps_train"]["forecast_kst_dtm"])
    ),
    train_gfs=frames["gfs_train"].assign(
      forecast_kst_dtm=pd.to_datetime(frames["gfs_train"]["forecast_kst_dtm"])
    ),
    test_ldaps=frames["ldaps_test"].assign(
      forecast_kst_dtm=pd.to_datetime(frames["ldaps_test"]["forecast_kst_dtm"])
    ),
    test_gfs=frames["gfs_test"].assign(
      forecast_kst_dtm=pd.to_datetime(frames["gfs_test"]["forecast_kst_dtm"])
    ),
    turbine_locations=turbineLocations,
  )
  print(f"  조립 완료 {time.perf_counter() - started:.1f}s — 피처 {len(pipeline.feature_columns)}개")

  # train 반출물에는 target을 함께 싣는다. Colab에서 원자료를 다시 읽을 수 없기 때문이다.
  labels = frames["train_labels"]
  trainExport = pipeline.train_matrix.reset_index(drop=True)
  if len(trainExport) != len(labels):
    raise RuntimeError(
      f"행 수가 어긋납니다 — feature {len(trainExport)} vs labels {len(labels)}. "
      "시간축 정렬이 깨졌습니다"
    )
  for column in targetCols:
    trainExport[column] = labels[column].to_numpy()
  testExport = pipeline.test_matrix.reset_index(drop=True)

  allowed = set(pipeline.feature_columns) | set(targetCols)
  assertNoRawColumns(trainExport, allowed, "train")
  assertNoRawColumns(testExport, set(pipeline.feature_columns), "test")
  print(f"  컬럼 검사 통과 — 원자료 격자 컬럼 없음 (train {trainExport.shape}, test {testExport.shape})")

  if arguments.dry_run:
    estimated = int(trainExport.memory_usage(deep=True).sum() + testExport.memory_usage(deep=True).sum())
    print(f"\n[dry-run] 파일을 쓰지 않았습니다. 메모리 기준 {formatBytes(estimated)}")
    return 0

  outputDir.mkdir(parents=True, exist_ok=True)
  written = {}
  for name, frame in (("train", trainExport), ("test", testExport)):
    target = outputDir / f"{name}.parquet"
    frame.to_parquet(target, index=False, compression="zstd")
    written[f"{name}.parquet"] = {
      "rows": int(len(frame)),
      "columns": int(frame.shape[1]),
      "bytes": target.stat().st_size,
      "sha256": sha256Of(target),
    }

  manifest = {
    "feature_set": config.name,
    "feature_set_sha256": resolved.sha256,
    "feature_columns": list(pipeline.feature_columns),
    "target_columns": list(targetCols),
    "files": written,
  }
  manifestPath = outputDir / "MANIFEST.json"
  manifestPath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

  exportedSize = sum(entry["bytes"] for entry in written.values())
  print("\n반출 완료 —")
  for name, entry in written.items():
    print(f"  {name:<16} {entry['rows']:>7,}행 × {entry['columns']:>3}열  {formatBytes(entry['bytes']):>10}")
  print(f"  MANIFEST.json    sha256 {len(written)}건 기록")
  print(f"\n  원자료 {formatBytes(rawSize)} → 반출 {formatBytes(exportedSize)}", end="")
  if exportedSize:
    print(f"  ({rawSize / exportedSize:.1f}배 축소)")
  else:
    print()
  print(f"\n이 디렉터리만 Colab에 올리세요: {outputDir}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
