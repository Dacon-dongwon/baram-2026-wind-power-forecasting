"""변형의 로컬 F0 점수 — S8·S10·S11 원장 기입용.

원장의 `local holdout total` 칸은 S1~S7이 전부 **F0 · `narrow` 보정** 기준이다. 그
기준으로 새 제출 셋을 채우려면 창 하나만 다시 돌리면 된다 — `W_2022_2023`의 outer
1회 + inner OOF 3회다.

두 경우에 쓴다.

- **S10·S11 (`lgbm` seed 43·44)** — `outputs/oof/`의 통제군 parquet은 seed 42뿐이라
  읽을 곳이 없다.
- **S8 (`cat_pooled`)** — 설계서 09 4.4절 (b′)가 명시했듯 **`cat_pooled + bias_metric`
  조합은 아홉 fold에서 한 번도 채점된 적이 없다.** 등록된 `+0.000294`는 무보정에서
  잰 값이고, 이 스크립트가 보정을 얹은 F0을 처음으로 만든다.

**이 값으로 무엇을 고르지 않는다.** S8·S10·S11은 전이율과 Public 잡음 바닥을 재는
제출이고(설계서 14 5절), 로컬 점수는 원장 일관성을 위한 기록일 뿐이다.
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd


def resolveProjectRoot() -> Path:
  here = Path(__file__).resolve().parent
  for candidate in [here, *here.parents]:
    if (candidate / "src" / "baram").is_dir():
      return candidate
  raise RuntimeError("src/baram을 찾지 못했습니다")


projectRoot = resolveProjectRoot()
if str(projectRoot / "src") not in sys.path:
  sys.path.insert(0, str(projectRoot / "src"))

from baram.calibration import (  # noqa: E402
  APPLIED_BIAS_GRID, DEFAULT_OOF_BLOCKS, SUBMISSION_BIAS_GRIDS,
  decompose_normalized, fit_bias_metric, fold_normalized_terms, inner_oof_blocks,
  normalized_terms,
)
from baram.feature_config import get_feature_set  # noqa: E402
from baram.features.turbine_metadata import load_turbine_locations  # noqa: E402
from baram.folds import FOLDS, TRAIN_WINDOWS, scoreable_targets, window_predict_ranges  # noqa: E402
from baram.gbm import make_catboost, make_lightgbm, run_window_pooled  # noqa: E402
from baram.metrics import TARGET_COLS  # noqa: E402

BASE_FEATURE_SET = "spatial_idw2_all_group"
FOLD = "F0"
# 두 팩토리 모두 `random_state`로 부른다 — `make_catboost()`가 `random_seed`로 옮긴다.
FACTORIES = {"lgbm": make_lightgbm, "cat": make_catboost}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", default="lgbm", choices=sorted(FACTORIES))
  parser.add_argument("--seeds", default="43,44", help="쉼표로 구분한 seed 목록")
  args = parser.parse_args()
  seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
  factory = FACTORIES[args.model]

  dataDir = next(
    (candidate / "data" / "raw" / "open" for candidate in [projectRoot, *projectRoot.parents]
     if (candidate / "data" / "raw" / "open" / "train" / "train_labels.csv").is_file()))
  read = lambda rel: pd.read_csv(dataDir / rel, encoding="utf-8-sig")
  labels = read("train/train_labels.csv")
  labels["kst_dtm"] = pd.to_datetime(labels["kst_dtm"])
  ldaps = read("train/ldaps_train.csv")
  gfs = read("train/gfs_train.csv")
  ldaps["forecast_kst_dtm"] = pd.to_datetime(ldaps["forecast_kst_dtm"])
  gfs["forecast_kst_dtm"] = pd.to_datetime(gfs["forecast_kst_dtm"])
  turbines = load_turbine_locations(dataDir / "info.xlsx")
  baseConfig = get_feature_set(BASE_FEATURE_SET)

  windowName = FOLDS[FOLD].train_window
  predictStart, predictEnd = window_predict_ranges()[windowName]
  columns = scoreable_targets(labels, FOLD)
  appliedGrid = np.asarray(SUBMISSION_BIAS_GRIDS[APPLIED_BIAS_GRID], dtype=float)
  print(f"{FOLD} · 창 {windowName} · 보정 {APPLIED_BIAS_GRID} · {args.model} · seed {seeds}",
        flush=True)

  for seed in seeds:
    started = time.perf_counter()
    makeEstimator = partial(factory, random_state=seed)
    outer = run_window_pooled(
      baseConfig, windowName, predictStart, predictEnd,
      labels=labels, ldaps=ldaps, gfs=gfs, turbine_locations=turbines,
      make_estimator=makeEstimator,
    ).predictions
    frames = []
    for split in inner_oof_blocks(*TRAIN_WINDOWS[windowName], blocks=DEFAULT_OOF_BLOCKS):
      frames.append(run_window_pooled(
        baseConfig, f"{windowName}#B{split.block}", split.predict_start, split.predict_end,
        labels=labels, ldaps=ldaps, gfs=gfs, turbine_locations=turbines,
        make_estimator=makeEstimator, train_bounds=split.bounds,
      ).predictions)
    oof = pd.concat(frames).sort_index()
    calibration = fit_bias_metric(
      normalized_terms(labels, oof, oof.index, TARGET_COLS), grid=appliedGrid)
    terms = fold_normalized_terms(labels, outer, FOLD, columns, scored_only=True)
    total, oneMinusNmae, ficr = decompose_normalized(terms, calibration)
    print(f"  seed {seed}: total {total:.6f}  1-NMAE {oneMinusNmae:.6f}  FICR {ficr:.6f}"
          f"  b {float(calibration.params['b']):+.3f}  [{time.perf_counter() - started:.1f}s]",
          flush=True)


if __name__ == "__main__":
  main()
