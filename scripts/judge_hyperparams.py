"""M14 하이퍼파라미터 판정 — outer 아홉 fold · 조건 A~G.

`search_hyperparams.py`가 `inner` OOF에서 고른 후보를 여기서 **처음으로** fold에
노출한다. 선택과 판정이 갈려 있다는 것이 이 사이클의 방법론 전부다(설계서 14 2절).

통제군은 학습하지 않는다 — `outputs/oof/`의 24개 parquet을 읽는다. 그것이 조건 A의
재현 게이트 재료이자 Δ의 분모다(설계서 11 10.7절 ⑥).

채택 조건은 설계서 11 5.2절 A~G를 그대로 쓴다. 문턱을 이 파일에서 고치지 않는다.
"""

from __future__ import annotations

import argparse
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
  APPLIED_BIAS_GRID, DEFAULT_OOF_BLOCKS, SUBMISSION_BIAS_GRIDS,
  decompose_normalized, fit_bias_metric, fold_normalized_terms, inner_oof_blocks,
  normalized_terms, price_band, score_normalized,
)
from baram.feature_config import get_feature_set  # noqa: E402
from baram.features.turbine_metadata import load_turbine_locations  # noqa: E402
from baram.folds import (  # noqa: E402
  FOLDS, RANK_THRESHOLD, TRAIN_WINDOWS, scoreable_targets, window_predict_ranges,
)
from baram.gbm import make_lightgbm, run_window_pooled  # noqa: E402
from baram.metrics import TARGET_COLS  # noqa: E402

sys.path.insert(0, str(projectRoot / "scripts"))
from search_hyperparams import CANDIDATES  # noqa: E402

BASE_FEATURE_SET = "spatial_idw2_all_group"
SEED = 42
OOF_DIR = projectRoot / "outputs" / "oof"

# 설계서 11 5.3절이 결과 이전에 고정한 값. **이 사이클에서 다시 재지 않는다.**
SIGMA_SEED = 0.001741
MULTIPLICITY_BIAS = 0.001473          # E[max of 3] x sigma_seed — 조건 D (K<=3)
EFFECTIVE_THRESHOLD = RANK_THRESHOLD + MULTIPLICITY_BIAS
BAND_NET_RATIO_FLOOR = 0.10           # 조건 E
SIGN_FLOOR = 7                        # 조건 B1·B2 (아홉 fold 중)
WINDOW_SIGN_FLOOR = 4                 # 조건 G (순방향 창 6개 중)

OOF_VARIANTS = ("3블록", "마지막 블록")
PRIMARY_VARIANT = "3블록"
METRICS = ("total", "1-NMAE", "FICR")

# 노트북 19 4절 출력 (2026-08-05). 노트북 20·21·22가 18/18 재현했다. 조건 A의 기준값이다.
REFERENCE_EXACT = {
  "none": {
    "F0": 0.6051389417389658, "F1": 0.6018974991160737, "F2": 0.604703293214322,
    "F3": 0.6035947868909796, "F4": 0.6033735283915863, "F5": 0.5664742540377556,
    "F6": 0.5813854676440555, "F7": 0.5856479651912221, "F8": 0.6012504773271561,
  },
  "narrow": {
    "F0": 0.6296746239258223, "F1": 0.624512769801943, "F2": 0.6254233157416255,
    "F3": 0.630341969386361, "F4": 0.6294890196567914, "F5": 0.5901547239848415,
    "F6": 0.6042496809475898, "F7": 0.621756378358181, "F8": 0.6185629288226344,
  },
}


def resolveDataDir(root: Path) -> Path:
  for candidate in [root, *root.parents]:
    dataDir = candidate / "data" / "raw" / "open"
    if (dataDir / "train" / "train_labels.csv").is_file():
      return dataDir
  raise RuntimeError("공식 데이터 디렉터리를 찾지 못했습니다")


def loadOfficial(dataDir: Path):
  read = lambda rel: pd.read_csv(dataDir / rel, encoding="utf-8-sig")
  labels = read("train/train_labels.csv")
  labels["kst_dtm"] = pd.to_datetime(labels["kst_dtm"])
  ldaps = read("train/ldaps_train.csv")
  gfs = read("train/gfs_train.csv")
  ldaps["forecast_kst_dtm"] = pd.to_datetime(ldaps["forecast_kst_dtm"])
  gfs["forecast_kst_dtm"] = pd.to_datetime(gfs["forecast_kst_dtm"])
  return labels, ldaps, gfs, load_turbine_locations(dataDir / "info.xlsx")


def loadControlPredictions(windowOrder):
  """통제군 24개 parquet. **학습 0회** — 이것이 Δ의 분모이자 조건 A의 재료다."""
  outer, inner = {}, {}
  drop = lambda frame: frame.drop(columns=["kst_dtm"], errors="ignore")
  for windowName in windowOrder:
    outer[windowName] = drop(pd.read_parquet(OOF_DIR / f"outer__{windowName}.parquet"))
    for block in range(1, DEFAULT_OOF_BLOCKS):
      inner[(windowName, block)] = drop(
        pd.read_parquet(OOF_DIR / f"inner__{windowName}__B{block}.parquet"))
  return outer, inner


def trainCandidate(overrides, windowOrder, windowRanges, context):
  """후보 하나의 outer 6회 + inner 18회. 통제군과 같은 호출 경로다."""
  labels, ldaps, gfs, turbines, baseConfig = context
  makeEstimator = partial(make_lightgbm, random_state=SEED, **overrides)
  outer, inner, seconds = {}, {}, 0.0
  for windowName, (predictStart, predictEnd) in windowRanges.items():
    started = time.perf_counter()
    run = run_window_pooled(
      baseConfig, windowName, predictStart, predictEnd,
      labels=labels, ldaps=ldaps, gfs=gfs, turbine_locations=turbines,
      make_estimator=makeEstimator,
    )
    seconds += time.perf_counter() - started
    outer[windowName] = run.predictions
  for windowName in windowOrder:
    for split in inner_oof_blocks(*TRAIN_WINDOWS[windowName], blocks=DEFAULT_OOF_BLOCKS):
      started = time.perf_counter()
      run = run_window_pooled(
        baseConfig, f"{windowName}#B{split.block}", split.predict_start, split.predict_end,
        labels=labels, ldaps=ldaps, gfs=gfs, turbine_locations=turbines,
        make_estimator=makeEstimator, train_bounds=split.bounds,
      )
      seconds += time.perf_counter() - started
      inner[(windowName, split.block)] = run.predictions
  return outer, inner, seconds


def oofTermsOf(innerPredictions, labels, windowName, variant):
  blocks = list(range(1, DEFAULT_OOF_BLOCKS))
  if variant == "마지막 블록":
    blocks = blocks[-1:]
  frame = pd.concat([innerPredictions[(windowName, block)] for block in blocks]).sort_index()
  return normalized_terms(labels, frame, frame.index, TARGET_COLS)


def foldScores(outerPredictions, innerPredictions, labels, foldOrder, foldWindow,
               foldColumns, appliedGrid):
  """창별 보정을 inner OOF에서 fit해 fold에 적용한다. 노트북 16·19~22와 같은 절차."""
  calibrations = {
    (windowName, variant): fit_bias_metric(
      oofTermsOf(innerPredictions, labels, windowName, variant), grid=appliedGrid)
    for windowName in outerPredictions for variant in OOF_VARIANTS
  }
  terms = {
    foldName: fold_normalized_terms(
      labels, outerPredictions[foldWindow[foldName]], foldName, foldColumns[foldName],
      scored_only=True)
    for foldName in foldOrder
  }
  rows = []
  for foldName in foldOrder:
    for variant in OOF_VARIANTS:
      calibration = calibrations[(foldWindow[foldName], variant)]
      total, oneMinusNmae, ficr = decompose_normalized(terms[foldName], calibration)
      rows.append({"fold": foldName, "OOF 범위": variant, "창": foldWindow[foldName],
                   "total": total, "1-NMAE": oneMinusNmae, "FICR": ficr,
                   "b": float(calibration.params["b"])})
  return pd.DataFrame(rows), terms, calibrations


def conditionA(controlFrame, controlTerms, foldOrder):
  """통제군이 노트북 19 값을 절대차 0.0으로 재현하는가."""
  rows = []
  primary = controlFrame[controlFrame["OOF 범위"] == PRIMARY_VARIANT].set_index("fold")
  for foldName in foldOrder:
    noneTotal = score_normalized(controlTerms[foldName])
    appliedTotal = float(primary.loc[foldName, "total"])
    rows.append({
      "fold": foldName,
      "none 차": abs(noneTotal - REFERENCE_EXACT["none"][foldName]),
      "narrow 차": abs(appliedTotal - REFERENCE_EXACT["narrow"][foldName]),
    })
  frame = pd.DataFrame(rows).set_index("fold")
  worst = float(frame.to_numpy().max())
  return bool(worst == 0.0), worst, frame


def bandTransition(controlTerms, controlCal, candidateTerms, candidateCal, foldOrder,
                   foldWindow):
  """조건 E — 「통제군 보정 후 → 후보 보정 후」 쌍. 아홉 fold 합산 (설계서 12 5.4절)."""
  rows = 0
  moved = better = worse = 0
  for foldName in foldOrder:
    windowName = foldWindow[foldName]
    controlFold = controlTerms[foldName]
    candidateFold = candidateTerms[foldName]
    for column, (predicted, actual) in controlFold.items():
      if actual.size == 0:
        continue
      candidatePredicted, candidateActual = candidateFold[column]
      before = price_band(np.abs(controlCal[(windowName, PRIMARY_VARIANT)](predicted) - actual))
      after = price_band(np.abs(
        candidateCal[(windowName, PRIMARY_VARIANT)](candidatePredicted) - candidateActual))
      rows += int(actual.size)
      moved += int((before != after).sum())
      better += int((after < before).sum())
      worse += int((after > before).sum())
  net = better - worse
  ratio = (net / moved) if moved else 0.0
  return {"평가 행": rows, "밴드 이동": moved, "좋아짐": better, "나빠짐": worse,
          "순증": net, "순증/이동": ratio,
          "통과": bool(net > 0 and ratio >= BAND_NET_RATIO_FLOOR)}


def judge(name, controlFrame, candidateFrame, controlTerms, controlCal,
          candidateTerms, candidateCal, foldOrder, foldWindow, forwardWindows):
  verdict = {"후보": name, "overrides": CANDIDATES[name]}
  deltas = {}
  for variant in OOF_VARIANTS:
    control = controlFrame[controlFrame["OOF 범위"] == variant].set_index("fold")
    candidate = candidateFrame[candidateFrame["OOF 범위"] == variant].set_index("fold")
    frame = pd.DataFrame({metric: candidate[metric] - control[metric] for metric in METRICS})
    deltas[variant] = frame.loc[foldOrder]

  primary = deltas[PRIMARY_VARIANT]
  meanTotal = float(primary["total"].mean())

  # 창 여섯 전부를 센다 — 노트북 22 "창 부호(양수/6)"과 같은 집계다. fold 아홉은 창을
  # 공유하므로 독립이 아니고(설계서 06 298-303행), 창 단위로 다시 세는 것이 조건 G다.
  windowMean = primary["total"].groupby([foldWindow[f] for f in foldOrder]).mean()
  forwardMean = windowMean

  b1 = int((primary["FICR"] > 0).sum())
  b2 = int((primary["1-NMAE"] > 0).sum())
  cell = ("확정" if meanTotal > RANK_THRESHOLD
          else "잠정" if meanTotal > 0 else "미달")
  adjusted = meanTotal - MULTIPLICITY_BIAS
  cellD = ("확정" if adjusted > RANK_THRESHOLD else "잠정" if adjusted > 0 else "미달")

  lastFrame = deltas["마지막 블록"]
  lastB1 = int((lastFrame["FICR"] > 0).sum())
  lastB2 = int((lastFrame["1-NMAE"] > 0).sum())
  lastMean = float(lastFrame["total"].mean())
  lastCell = ("확정" if lastMean > RANK_THRESHOLD else "잠정" if lastMean > 0 else "미달")
  fPass = bool((lastB1 >= SIGN_FLOOR) == (b1 >= SIGN_FLOOR)
               and (lastB2 >= SIGN_FLOOR) == (b2 >= SIGN_FLOOR)
               and lastCell == cell)

  band = bandTransition(controlTerms, controlCal, candidateTerms, candidateCal,
                        foldOrder, foldWindow)
  gCount = int((forwardMean > 0).sum())

  verdict.update({
    "Δ(total) 평균": meanTotal,
    "Δ(1-NMAE) 평균": float(primary["1-NMAE"].mean()),
    "Δ(FICR) 평균": float(primary["FICR"].mean()),
    "순위 문턱 대비": meanTotal / RANK_THRESHOLD,
    "D 보정 후": adjusted,
    "B1 (FICR 부호)": f"{b1}/9", "B1 통과": bool(b1 >= SIGN_FLOOR),
    "B2 (1-NMAE 부호)": f"{b2}/9", "B2 통과": bool(b2 >= SIGN_FLOOR),
    "C 칸": cell, "D 칸": cellD,
    "E": band, "E 통과": band["통과"],
    "F 통과": fPass, "F 마지막블록": {"B1": f"{lastB1}/9", "B2": f"{lastB2}/9",
                                    "C": lastCell, "Δ평균": lastMean},
    "G (창 부호)": f"{gCount}/{len(forwardMean)}", "G 통과": bool(gCount >= WINDOW_SIGN_FLOOR),
    "fold별 Δ": primary.reset_index().to_dict("records"),
    "창별 Δ(total)": {str(k): float(v) for k, v in windowMean.items()},
  })
  passed = all([verdict["B1 통과"], verdict["B2 통과"], cell != "미달",
                verdict["E 통과"], fPass, verdict["G 통과"]])
  verdict["일곱 통과"] = bool(passed)
  verdict["판정"] = ("채택" if passed and cellD == "확정"
                     else "잠정" if passed else "기각")
  return verdict


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--candidates", required=True,
                      help="쉼표로 구분. outer에는 셋까지만 올린다(설계서 14 2.1절)")
  parser.add_argument("--out", default="")
  args = parser.parse_args()

  selected = [name.strip() for name in args.candidates.split(",") if name.strip()]
  unknown = [name for name in selected if name not in CANDIDATES]
  if unknown:
    raise SystemExit(f"격자에 없는 후보: {unknown}")
  if len(selected) > 3:
    raise SystemExit(
      f"outer 후보는 셋까지입니다 (설계서 14 2.1절 · 조건 D 편향). 받은 수: {len(selected)}")

  dataDir = resolveDataDir(projectRoot)
  labels, ldaps, gfs, turbines = loadOfficial(dataDir)
  baseConfig = get_feature_set(BASE_FEATURE_SET)
  context = (labels, ldaps, gfs, turbines, baseConfig)

  windowRanges = window_predict_ranges()
  windowOrder = list(windowRanges)
  foldOrder = list(FOLDS)
  foldWindow = {name: FOLDS[name].train_window for name in foldOrder}
  foldColumns = {name: scoreable_targets(labels, name) for name in foldOrder}
  # 조건 G는 창 여섯 전부를 센다(judge()의 주석). 방향은 표시용으로만 남긴다 —
  # `FOLDS[...].direction`의 값은 "순방향"이 아니라 '순'·'역'이다.
  forwardWindows = {foldWindow[name] for name in foldOrder if FOLDS[name].direction == "순"}
  appliedGrid = np.asarray(SUBMISSION_BIAS_GRIDS[APPLIED_BIAS_GRID], dtype=float)

  print(f"후보 {selected} · 창 {len(windowOrder)} · fold {len(foldOrder)}")
  print(f"조건 G는 창 {len(windowOrder)}개 전부를 센다 (순 fold의 창: {sorted(forwardWindows)})")
  print("통제군은 outputs/oof/ parquet — 학습 0회", flush=True)

  controlOuter, controlInner = loadControlPredictions(windowOrder)
  controlFrame, controlTerms, controlCal = foldScores(
    controlOuter, controlInner, labels, foldOrder, foldWindow, foldColumns, appliedGrid)

  aPass, aWorst, aFrame = conditionA(controlFrame, controlTerms, foldOrder)
  print(f"\n조건 A 재현 게이트 : {'통과' if aPass else '실패'}  (최대 절대차 {aWorst:.3e})")
  if not aPass:
    print(aFrame.to_string())
    raise SystemExit("조건 A 실패 — 바뀐 것은 후보가 아니라 배관이다. 판정하지 않는다")

  verdicts = []
  for name in selected:
    started = time.perf_counter()
    outer, inner, trainSeconds = trainCandidate(
      CANDIDATES[name], windowOrder, windowRanges, context)
    frame, terms, calibration = foldScores(
      outer, inner, labels, foldOrder, foldWindow, foldColumns, appliedGrid)
    verdict = judge(name, controlFrame, frame, controlTerms, controlCal, terms,
                    calibration, foldOrder, foldWindow, forwardWindows)
    verdict["학습 초"] = round(trainSeconds, 1)
    verdicts.append(verdict)
    print(f"\n{'=' * 88}\n{name}  {CANDIDATES[name]}   [{time.perf_counter() - started:.1f}s]")
    print(f"  Δ(total) {verdict['Δ(total) 평균']:+.6f}  (문턱 {RANK_THRESHOLD:.4f}의 "
          f"{verdict['순위 문턱 대비']:.2f}배)   D 보정 후 {verdict['D 보정 후']:+.6f}")
    print(f"  Δ(1-NMAE) {verdict['Δ(1-NMAE) 평균']:+.6f}   "
          f"Δ(FICR) {verdict['Δ(FICR) 평균']:+.6f}")
    print(f"  B1 {verdict['B1 (FICR 부호)']} {'O' if verdict['B1 통과'] else 'X'}   "
          f"B2 {verdict['B2 (1-NMAE 부호)']} {'O' if verdict['B2 통과'] else 'X'}   "
          f"C {verdict['C 칸']}   D {verdict['D 칸']}   "
          f"E {verdict['E']['순증']:+d}/{verdict['E']['밴드 이동']}="
          f"{verdict['E']['순증/이동']:+.4f} {'O' if verdict['E 통과'] else 'X'}   "
          f"F {'O' if verdict['F 통과'] else 'X'}   "
          f"G {verdict['G (창 부호)']} {'O' if verdict['G 통과'] else 'X'}")
    print(f"  판정 : {verdict['판정']}", flush=True)

  outPath = Path(args.out) if args.out else projectRoot / "outputs" / "hpjudge.json"
  outPath.write_text(json.dumps({
    "조건 A": {"통과": aPass, "최대 절대차": aWorst},
    "문턱": {"순위": RANK_THRESHOLD, "다중비교": MULTIPLICITY_BIAS,
             "실효": EFFECTIVE_THRESHOLD, "밴드 비율": BAND_NET_RATIO_FLOOR},
    "판정": verdicts,
  }, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
  print(f"\n결과 : {outPath.relative_to(projectRoot).as_posix()}")


if __name__ == "__main__":
  main()
