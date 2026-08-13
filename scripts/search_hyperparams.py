"""M14 하이퍼파라미터 탐색 — 1차 스크리닝.

이 저장소가 한 번도 열지 않은 축이다. `LIGHTGBM_PARAMS`는 노트북 15 Decision Box ㉔에서
"fold 성적에 맞추지 않는다"는 이유로 고정됐고, 그 뒤 M4~M13은 피처·보정·앙상블·조건부
규칙·시퀀스망을 각각 소진하면서 파라미터를 한 번도 건드리지 않았다.

**선택은 inner OOF에서만 한다.** fold 채점에 쓰는 outer 예측은 이 스크립트가 만들지
않는다 — 후보를 고른 뒤 판정 단계에서 한 번만 돈다. 그래야 아홉 fold가 선택에
오염되지 않는다(설계서 06 5.4절과 같은 취지를 로컬 축에 적용한 것이다).

격자는 이 파일에 고정된다. 실행 결과를 보고 격자를 늘리지 않는다.
"""

from __future__ import annotations

import json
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
  DEFAULT_OOF_BLOCKS,
  decompose_normalized,
  fit_bias_metric,
  inner_oof_blocks,
  normalized_terms,
)
from baram.feature_config import get_feature_set  # noqa: E402
from baram.features.turbine_metadata import load_turbine_locations  # noqa: E402
from baram.folds import TRAIN_WINDOWS  # noqa: E402
from baram.gbm import LIGHTGBM_PARAMS, make_lightgbm, run_window_pooled  # noqa: E402
from baram.metrics import TARGET_COLS  # noqa: E402

BASE_FEATURE_SET = "spatial_idw2_all_group"
SEED = 42

# --- 사전 등록: 스크리닝 창 ---------------------------------------------------------
# 창 6개 전부를 돌면 후보당 18회다. 1차는 3개로 줄이고 상위 후보만 전 창으로 올린다.
# 세 창은 학습 규모(1년·2년·1.5년)가 서로 다르도록 골랐다 — 파라미터의 용량 효과가
# 학습 규모에 의존하므로 한 규모만 보면 편향된다.
SCREEN_WINDOWS = ("W_2022_2023", "W_2023_2024H1", "W_2024")
FULL_WINDOWS = tuple(TRAIN_WINDOWS)

# --- 사전 등록: 격자 ----------------------------------------------------------------
# 축마다 하나씩 먼저 재고, 이긴 축만 2차에서 조합한다. 조합부터 시작하면 어느 축이
# 움직였는지 못 가른다.
CANDIDATES: dict[str, dict] = {
  # 목적함수 축 — 대회 지표가 절대오차(NMAE) 기반인데 통제군은 LightGBM 기본값 L2다.
  "l1": {"objective": "l1"},
  "l1_n2000": {"objective": "l1", "n_estimators": 2000},
  "huber": {"objective": "huber"},
  "fair": {"objective": "fair"},
  # 용량 축 — lr 0.03 x 800 트리는 이 규모에서 보수적일 수 있다.
  "n1600": {"n_estimators": 1600},
  "n2000_lr02": {"n_estimators": 2000, "learning_rate": 0.02},
  # 복잡도 축
  "leaves63": {"num_leaves": 63},
  "leaves127_mcs50": {"num_leaves": 127, "min_child_samples": 50},
  # 정규화 축
  "mcs15": {"min_child_samples": 15},
  "col03": {"colsample_bytree": 0.3},
  "lambda5": {"reg_lambda": 5.0},
  # --- 2차: 이긴 축만 조합한다 (설계서 14 3절이 등록한 절차) -------------------------
  # 1차에서 양수였던 축은 셋 — 목적함수(`l1` +0.003187) · 정규화 약화(`mcs15` +0.001023)
  # · 복잡도(`leaves63` +0.000390). 용량 축은 셋 다 음수라 조합에 넣지 않는다.
  # 성분이 갈린다는 것이 조합의 근거다 — `l1`은 1-NMAE·FICR 둘 다 양수인데
  # `mcs15`·`leaves63`은 FICR 쪽이다.
  "l1_mcs15": {"objective": "l1", "min_child_samples": 15},
  "l1_leaves63": {"objective": "l1", "num_leaves": 63},
  "l1_mcs15_leaves63": {"objective": "l1", "min_child_samples": 15, "num_leaves": 63},
}


def loadOfficial(dataDir: Path):
  read = lambda rel: pd.read_csv(dataDir / rel, encoding="utf-8-sig")
  labels = read("train/train_labels.csv")
  labels["kst_dtm"] = pd.to_datetime(labels["kst_dtm"])
  ldaps = read("train/ldaps_train.csv")
  gfs = read("train/gfs_train.csv")
  ldaps["forecast_kst_dtm"] = pd.to_datetime(ldaps["forecast_kst_dtm"])
  gfs["forecast_kst_dtm"] = pd.to_datetime(gfs["forecast_kst_dtm"])
  turbines = load_turbine_locations(dataDir / "info.xlsx")
  return labels, ldaps, gfs, turbines


def resolveDataDir(root: Path) -> Path:
  for candidate in [root, *root.parents]:
    dataDir = candidate / "data" / "raw" / "open"
    if (dataDir / "train" / "train_labels.csv").is_file():
      return dataDir
  raise RuntimeError("공식 데이터 디렉터리를 찾지 못했습니다")


def scoredColumns(labels: pd.DataFrame, index) -> list[str]:
  """그 구간에서 라벨이 실제로 있는 target만. Group 3은 2022 라벨이 0행이다."""
  subset = labels.loc[index]
  return [column for column in TARGET_COLS if subset[column].notna().any()]


def innerOofPredictions(candidateName, overrides, windows, context):
  """후보 하나의 inner OOF 예측을 창별로 만든다. outer는 만들지 않는다."""
  labels, ldaps, gfs, turbines, baseConfig = context
  makeEstimator = partial(make_lightgbm, random_state=SEED, **overrides)
  perWindow, elapsedTotal, runs = {}, 0.0, 0
  for windowName in windows:
    splits = inner_oof_blocks(*TRAIN_WINDOWS[windowName], blocks=DEFAULT_OOF_BLOCKS)
    frames = []
    for split in splits:
      started = time.perf_counter()
      run = run_window_pooled(
        baseConfig, f"{windowName}#B{split.block}", split.predict_start, split.predict_end,
        labels=labels, ldaps=ldaps, gfs=gfs, turbine_locations=turbines,
        make_estimator=makeEstimator, train_bounds=split.bounds,
      )
      elapsedTotal += time.perf_counter() - started
      runs += 1
      frames.append(run.predictions)
    perWindow[windowName] = pd.concat(frames).sort_index()
  return perWindow, elapsedTotal, runs


def scoreOof(perWindow, labels):
  """창별 inner OOF에 bias_metric을 fit해 적용하고 total/1-NMAE/FICR을 낸다.

  fit과 평가가 같은 OOF라 절대값은 낙관적이다. 그러나 **모든 후보가 같은 절차를 밟으므로
  후보 간 비교는 공정하다.** 여기서 고른 하나만 outer 아홉 fold로 정직하게 판정한다.
  """
  rows = []
  for windowName, predictions in perWindow.items():
    columns = scoredColumns(labels, predictions.index)
    terms = normalized_terms(labels, predictions, predictions.index, columns)
    calibration = fit_bias_metric(terms)
    total, oneMinusNmae, ficr = decompose_normalized(terms, calibration)
    rawTotal, _, _ = decompose_normalized(terms, None)
    rows.append({
      "창": windowName, "total": total, "1-NMAE": oneMinusNmae, "FICR": ficr,
      "raw_total": rawTotal, "b": float(calibration.params["b"]),
    })
  return pd.DataFrame(rows)


def main() -> None:
  import argparse

  parser = argparse.ArgumentParser()
  parser.add_argument("--full", action="store_true", help="창 6개 전부 (2차 정밀)")
  parser.add_argument("--only", default="", help="쉼표로 구분한 후보 이름만 실행")
  parser.add_argument("--out", default="", help="결과 JSON 경로")
  args = parser.parse_args()

  windows = FULL_WINDOWS if args.full else SCREEN_WINDOWS
  selected = ([name.strip() for name in args.only.split(",") if name.strip()]
              if args.only else list(CANDIDATES))
  unknown = [name for name in selected if name not in CANDIDATES and name != "control"]
  if unknown:
    raise SystemExit(f"격자에 없는 후보: {unknown}  (격자는 이 파일에 고정돼 있다)")

  dataDir = resolveDataDir(projectRoot)
  labels, ldaps, gfs, turbines = loadOfficial(dataDir)
  baseConfig = get_feature_set(BASE_FEATURE_SET)
  context = (labels, ldaps, gfs, turbines, baseConfig)

  print(f"창 {len(windows)}개 · 후보 {len(selected)}개 · 블록 {DEFAULT_OOF_BLOCKS - 1}개/창")
  print(f"창: {list(windows)}")
  print(f"통제군 파라미터: {LIGHTGBM_PARAMS}")
  print("=" * 92, flush=True)

  results = {}
  # 통제군도 같은 코드 경로로 다시 돈다. 디스크의 parquet은 창 6개 전부라 스크리닝
  # 3창과 범위가 다르고, 무엇보다 **같은 함수로 잰 값끼리** 빼야 Δ가 의미를 갖는다.
  for name in ["control", *selected]:
    overrides = {} if name == "control" else CANDIDATES[name]
    started = time.perf_counter()
    perWindow, trainSeconds, runs = innerOofPredictions(name, overrides, windows, context)
    frame = scoreOof(perWindow, labels)
    meanTotal = float(frame["total"].mean())
    results[name] = {
      "overrides": overrides,
      "창별": frame.to_dict("records"),
      "total 평균": meanTotal,
      "1-NMAE 평균": float(frame["1-NMAE"].mean()),
      "FICR 평균": float(frame["FICR"].mean()),
      "학습 초": round(trainSeconds, 1),
      "학습 횟수": runs,
    }
    delta = meanTotal - results["control"]["total 평균"]
    print(f"{name:18s} total {meanTotal:.6f}  Δ {delta:+.6f}"
          f"  1-NMAE {frame['1-NMAE'].mean():.6f}  FICR {frame['FICR'].mean():.6f}"
          f"  [{time.perf_counter() - started:6.1f}s · {runs}회]", flush=True)

  ordered = sorted(
    ((name, payload["total 평균"] - results["control"]["total 평균"])
     for name, payload in results.items() if name != "control"),
    key=lambda pair: pair[1], reverse=True,
  )
  print("=" * 92)
  print("Δ(total) 내림차순 — inner OOF 기준. 이것은 **선택용**이고 판정이 아니다.")
  for rank, (name, delta) in enumerate(ordered, start=1):
    print(f"  {rank:2d}. {name:18s} {delta:+.6f}   {CANDIDATES[name]}")

  outPath = Path(args.out) if args.out else (
    projectRoot / "outputs" / f"hpsearch_{'full' if args.full else 'screen'}.json")
  outPath.parent.mkdir(parents=True, exist_ok=True)
  outPath.write_text(json.dumps({
    "windows": list(windows), "seed": SEED, "feature_set": BASE_FEATURE_SET,
    "control_params": {k: v for k, v in LIGHTGBM_PARAMS.items()},
    "results": results, "ranking": ordered,
  }, ensure_ascii=False, indent=2), encoding="utf-8")
  # `--out`으로 받은 상대 경로는 projectRoot 밖일 수 있다. 표시 때문에 예외를 내지
  # 않는다 — 결과 파일은 이미 쓰였고, 여기서 터지면 마지막 줄만 잃는 게 아니라
  # 종료 코드가 실패로 바뀐다.
  try:
    shown = outPath.resolve().relative_to(projectRoot).as_posix()
  except ValueError:
    shown = str(outPath)
  print(f"\n결과 : {shown}")


if __name__ == "__main__":
  main()
