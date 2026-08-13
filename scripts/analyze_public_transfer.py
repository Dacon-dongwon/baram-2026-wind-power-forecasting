"""Public 잡음 바닥과 증폭 판정 — 열두 제출 전부 (설계서 14 14절).

S3·S10·S11은 **시드만 다르다**(42·43·44). 셋의 Public 점수는 이 저장소에서 처음으로
"아무것도 바꾸지 않은 변경이 Public을 얼마나 움직이는가"를 직접 잰다. 그 산포가
S5·S6·S7·S8·S9·S12의 `ΔPublic`을 읽을 분모다(설계서 14 11.9절).

증폭선은 **전부 제출 이전에 고정된 값**이다 — 설계서 09 3.2절이 등록한
`max(3·|Δlocal|, 2·σ_paired)`이고 `σ_paired = 0.00211`은 노트북 12의 로컬
부트스트랩이다. 이 스크립트는 그 선을 **재계산하지도 개정하지도 않는다.** 아래
`REGISTERED_LINES`는 설계서 09 3.2절과 설계서 14 12절의 표를 그대로 옮긴 상수다.

**이 스크립트로 후보나 기준선을 다시 고르지 않는다.** 운영 조합은 어느 Public
결과에서도 `lgbm_pooled` + `bias_metric`이며, M14 판정은 기각 그대로다.

실행:
  python scripts/analyze_public_transfer.py
  python scripts/analyze_public_transfer.py --ledger outputs/submission_ledger_draft.csv
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = REPO_ROOT / "outputs" / "submission_ledger_draft.csv"

# 통제군 — 운영 조합이자 모든 ΔPublic의 기준점이다.
BASELINE_SLOT = "S3"

# 시드만 다른 셋. 잡음 바닥은 이 셋에서만 잰다.
SEED_TRIPLET = {"S3": 42, "S10": 43, "S11": 44}

# 제출 **이전에** 고정된 증폭선과 그것을 만든 `Δlocal`. 설계서 09 3.2·16.2절 ·
# 설계서 14 12절. S10·S11은 잡음 바닥 자체를 재는 제출이라 판정선이 없다
# (비교 대상이 아니라 분모다).
#
# **주의 — 원장의 `local holdout total` 격차를 여기 쓰면 안 된다.** 원장 칸은
# F0 · `narrow` 보정 한 fold이고, 증폭선을 만든 `Δlocal`은 제출마다 근거가 다르다
# (S5~S7은 설계서 09 실측, S9·S12는 아홉 fold outer Δ). 선은 등록된 값으로만 읽는다.
REGISTERED = {
  "S5": {"deltaLocal": -0.001493, "line": 0.00448},
  "S6": {"deltaLocal": -0.000692, "line": 0.00422},
  "S7": {"deltaLocal": -0.000104, "line": 0.00422},
  "S8": {"deltaLocal": +0.000294, "line": 0.00422},
  "S9": {"deltaLocal": +0.002831, "line": 0.008493},
  "S12": {"deltaLocal": +0.003091, "line": 0.009273},
}

# S8은 제출 **전에** F0에서 다시 재였고 부호가 뒤집혔다(설계서 14 11.8절).
# 등록값과 재측정값 둘 다 남긴다 — 어느 쪽으로도 판정하지 않기 위해서다.
S8_REMEASURED_DELTA_LOCAL = -0.001571

# 노트북 12가 로컬 부트스트랩으로 잰 값. 증폭선의 바닥 항을 만든 상수다.
REGISTERED_SIGMA_PAIRED = 0.00211

# 설계서 09 13.5절 — `|Δlocal|`이 잡음 이하인 제출은 묶음 부호 검정에서 뺀다.
SIGN_TEST_EXCLUDED = {"S7"}


def loadLedger(path: Path) -> pd.DataFrame:
  frame = pd.read_csv(path)
  needed = ["slot", "local holdout total", "public_score",
            "public_one_minus_nmae", "public_ficr"]
  missing = [column for column in needed if column not in frame.columns]
  if missing:
    raise SystemExit(f"[중단] 원장에 필요한 열이 없습니다: {missing}")
  scored = frame[frame["public_score"].notna()].copy()
  if scored.empty:
    raise SystemExit("[중단] Public 점수가 기입된 행이 없습니다")
  return scored.set_index("slot")


def sampleStdev(values) -> float:
  """표본 표준편차(n-1). n=3이라 자유도가 2뿐이며 그 사실을 호출부가 보고한다."""
  count = len(values)
  mean = sum(values) / count
  variance = sum((value - mean) ** 2 for value in values) / (count - 1)
  return math.sqrt(variance)


def chiSquareIntervalFactors(degreesOfFreedom: int) -> tuple[float, float]:
  """표준편차 95% 구간의 곱셈 계수. 자유도 2만 쓰므로 표값을 그대로 박는다."""
  if degreesOfFreedom != 2:
    raise ValueError("자유도 2 외에는 계수를 등록하지 않았습니다")
  # χ²(2) 상·하위 2.5% 분위 = 7.3778 · 0.05064
  return math.sqrt(2 / 7.3778), math.sqrt(2 / 0.05064)


def measureNoiseFloor(ledger: pd.DataFrame) -> dict:
  """시드만 다른 셋에서 성분별 잡음 바닥을 잰다."""
  slots = list(SEED_TRIPLET)
  columns = {
    "total": "public_score",
    "1-NMAE": "public_one_minus_nmae",
    "FICR": "public_ficr",
  }
  result = {}
  for label, column in columns.items():
    values = [float(ledger.loc[slot, column]) for slot in slots]
    stdev = sampleStdev(values)
    lowFactor, highFactor = chiSquareIntervalFactors(len(values) - 1)
    result[label] = {
      "values": dict(zip(slots, values)),
      "mean": sum(values) / len(values),
      "stdev": stdev,
      "range": max(values) - min(values),
      "ci95": (stdev * lowFactor, stdev * highFactor),
    }
  return result


def buildAmplificationTable(ledger: pd.DataFrame, seedStdev: float) -> pd.DataFrame:
  """등록된 증폭선으로 판정한다. 선도 `Δlocal`도 재계산하지 않는다."""
  baseline = ledger.loc[BASELINE_SLOT]
  rows = []
  for slot in ledger.index:
    if slot == BASELINE_SLOT:
      continue
    deltaPublic = float(ledger.loc[slot, "public_score"]) - float(baseline["public_score"])
    registered = REGISTERED.get(slot, {})
    deltaLocal = registered.get("deltaLocal")
    line = registered.get("line")
    rows.append({
      "slot": slot,
      "Δlocal(등록)": deltaLocal,
      "ΔPublic": deltaPublic,
      "Δ(1-NMAE)": (float(ledger.loc[slot, "public_one_minus_nmae"])
                    - float(baseline["public_one_minus_nmae"])),
      "Δ(FICR)": float(ledger.loc[slot, "public_ficr"]) - float(baseline["public_ficr"]),
      "F0 격차": (float(ledger.loc[slot, "local holdout total"])
                - float(baseline["local holdout total"])),
      "|ΔP|/σ_seed": abs(deltaPublic) / seedStdev,
      "증폭선": line,
      "선 대비": (abs(deltaPublic) / line) if line else None,
      "부호 일치": ((deltaLocal * deltaPublic) > 0) if deltaLocal is not None else None,
      "판정": ("증폭 아님" if line and abs(deltaPublic) <= line
             else "증폭" if line else "판정선 없음 (분모)"),
    })
  return pd.DataFrame(rows).set_index("slot")


def spearman(left, right) -> float:
  """순위 상관. scipy 없이 계산한다 — requirements-ci.txt에 없다."""
  def ranks(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    result = [0.0] * len(values)
    position = 0
    while position < len(order):
      end = position
      while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
        end += 1
      shared = (position + end) / 2 + 1
      for index in range(position, end + 1):
        result[order[index]] = shared
      position = end + 1
    return result

  leftRanks, rightRanks = ranks(left), ranks(right)
  count = len(left)
  leftMean = sum(leftRanks) / count
  rightMean = sum(rightRanks) / count
  covariance = sum((a - leftMean) * (b - rightMean) for a, b in zip(leftRanks, rightRanks))
  leftSpread = math.sqrt(sum((a - leftMean) ** 2 for a in leftRanks))
  rightSpread = math.sqrt(sum((b - rightMean) ** 2 for b in rightRanks))
  return covariance / (leftSpread * rightSpread)


def formatSigned(value: float, digits: int = 7) -> str:
  return f"{value:+.{digits}f}"


def report(ledger: pd.DataFrame) -> None:
  floor = measureNoiseFloor(ledger)
  seedStdev = floor["total"]["stdev"]

  print("=" * 78)
  print("1. Public 잡음 바닥 — 시드만 다른 셋 (S3·S10·S11 · seed 42·43·44)")
  print("=" * 78)
  print(f"{'성분':<8}{'seed42':>13}{'seed43':>13}{'seed44':>13}{'표본 sd':>12}{'범위':>12}")
  for label, stats in floor.items():
    values = stats["values"]
    print(f"{label:<8}{values['S3']:>13.7f}{values['S10']:>13.7f}{values['S11']:>13.7f}"
          f"{stats['stdev']:>12.7f}{stats['range']:>12.7f}")
  print()
  low, high = floor["total"]["ci95"]
  print(f"σ_seed(total) = {seedStdev:.7f}  ·  95% 구간 [{low:.7f}, {high:.7f}] (자유도 2)")
  print(f"등록된 σ_paired (노트북 12 로컬 부트스트랩) = {REGISTERED_SIGMA_PAIRED:.5f}"
        f"  ·  비 = {seedStdev / REGISTERED_SIGMA_PAIRED:.3f}")
  ficrShare = floor["FICR"]["stdev"] / floor["1-NMAE"]["stdev"]
  # total = (1-NMAE + FICR)/2 이므로 FICR 단독 분산 기여는 Var(FICR)/4다.
  ficrVarianceShare = (floor["FICR"]["stdev"] ** 2 / 4) / (seedStdev ** 2)
  print(f"FICR sd / (1-NMAE) sd = {ficrShare:.2f}배"
        f"  ·  total 분산 중 FICR 단독 기여 = {ficrVarianceShare * 100:.1f}%")
  print()

  print("=" * 78)
  print("2. 증폭 판정 — 선도 Δlocal도 전부 제출 이전에 등록된 값이다")
  print("=" * 78)
  table = buildAmplificationTable(ledger, seedStdev)
  header = (f"{'제출':<6}{'Δlocal(등록)':>14}{'ΔPublic':>12}{'Δ(1-NMAE)':>12}{'Δ(FICR)':>12}"
            f"{'|ΔP|/σ':>9}{'증폭선':>10}{'선대비':>9}  부호   판정")
  print(header)
  for slot, row in table.iterrows():
    line = f"{row['증폭선']:.6f}" if pd.notna(row["증폭선"]) else "—"
    versus = f"{row['선 대비']:.2f}" if pd.notna(row["선 대비"]) else "—"
    local = formatSigned(row["Δlocal(등록)"], 6) if pd.notna(row["Δlocal(등록)"]) else "미등록"
    sign = "—" if row["부호 일치"] is None else ("일치" if row["부호 일치"] else "불일치")
    print(f"{slot:<6}{local:>14}{formatSigned(row['ΔPublic'], 6):>12}"
          f"{formatSigned(row['Δ(1-NMAE)'], 6):>12}{formatSigned(row['Δ(FICR)'], 6):>12}"
          f"{row['|ΔP|/σ_seed']:>9.2f}{line:>10}{versus:>9}  {sign:<5} {row['판정']}")
  judged = table[table["증폭선"].notna()]
  print()
  print(f"판정 대상 {len(judged)}건 중 **증폭 {int((judged['판정'] == '증폭').sum())}건**")
  print()

  print("=" * 78)
  print("3. 묶음 부호 검정 (설계서 09 3.3절) — 부정 쪽에서만 결정적인 약한 검정")
  print("=" * 78)
  eligible = [slot for slot in ["S5", "S6", "S7", "S8"]
              if slot in table.index and slot not in SIGN_TEST_EXCLUDED]
  matched = sum(1 for slot in eligible if table.loc[slot, "부호 일치"])
  print(f"  적격 {len(eligible)}건 ({', '.join(eligible)}) — S7 제외(설계서 09 13.5절)")
  print(f"  부호 일치 {matched}/{len(eligible)}  (등록된 Δlocal 기준)")
  s8Alternative = (S8_REMEASURED_DELTA_LOCAL * float(table.loc["S8", "ΔPublic"])) > 0
  print(f"  S8을 F0 재측정값({S8_REMEASURED_DELTA_LOCAL:+.6f} · 설계서 14 11.8절)으로 읽으면"
        f" {matched - (0 if s8Alternative else 1)}/{len(eligible)}")
  print("  → 3.3절이 '부정 쪽에서만 결정적'으로 등록했으므로 어느 쪽도 판정이 아니다.")
  print()

  print("=" * 78)
  print("4. 시드 변경이 실제 축들보다 크게 움직였는가")
  print("=" * 78)
  seedSwing = abs(float(ledger.loc["S11", "public_score"])
                  - float(ledger.loc[BASELINE_SLOT, "public_score"]))
  print(f"S11(시드만 바꾼 무효 변경)의 |ΔPublic| = {seedSwing:.7f}")
  for slot in ["S5", "S6", "S7", "S8"]:
    magnitude = abs(table.loc[slot, "ΔPublic"])
    verdict = "시드가 더 크다" if seedSwing > magnitude else "축이 더 크다"
    print(f"  vs {slot}: |ΔPublic| = {magnitude:.7f}  →  {verdict}")
  print()

  print("=" * 78)
  print("5. local ↔ Public 격차")
  print("=" * 78)
  gaps = (ledger["public_score"].astype(float)
          - ledger["local holdout total"].astype(float)).sort_values()
  for slot, gap in gaps.items():
    print(f"  {slot:<5}{formatSigned(gap, 6)}")
  print()
  pooled = [slot for slot in ledger.index if slot not in {"S1", "S2", "S4"}]
  withoutL1 = [slot for slot in pooled if slot not in {"S9", "S12"}]
  for label, slots in [("열두 제출 전부", list(ledger.index)),
                       ("pooled 아홉만", pooled),
                       ("pooled에서 l1 둘을 뺀 일곱", withoutL1)]:
    rho = spearman([float(ledger.loc[slot, "local holdout total"]) for slot in slots],
                   [float(ledger.loc[slot, "public_score"]) for slot in slots])
    print(f"  Spearman ({label}, n={len(slots)}) = {rho:+.3f}")
  print()
  localSpread = (max(float(ledger.loc[slot, "local holdout total"]) for slot in pooled)
                 - min(float(ledger.loc[slot, "local holdout total"]) for slot in pooled))
  publicSpread = (max(float(ledger.loc[slot, "public_score"]) for slot in pooled)
                  - min(float(ledger.loc[slot, "public_score"]) for slot in pooled))
  print(f"  pooled 아홉의 Public 폭 = {publicSpread:.6f} = {publicSpread / seedStdev:.2f} σ_seed")
  print(f"  pooled 아홉의 로컬 F0 폭 = {localSpread:.6f}")
  print()

  print("=" * 78)
  print("6. Public 순위 — 최고점이 무엇인가")
  print("=" * 78)
  ranked = ledger["public_score"].astype(float).sort_values(ascending=False)
  for position, (slot, score) in enumerate(ranked.items(), start=1):
    note = " ← 시드만 바꾼 제출" if slot in {"S10", "S11"} else ""
    note = " ← 운영 조합" if slot == BASELINE_SLOT else note
    print(f"  {position:>2}. {slot:<5}{score:.7f}"
          f"   (local {float(ledger.loc[slot, 'local holdout total']):.6f}){note}")


def main() -> int:
  parser = argparse.ArgumentParser(description="Public 잡음 바닥과 증폭 판정")
  parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER,
                      help=f"원장 CSV 경로 (기본: {DEFAULT_LEDGER})")
  arguments = parser.parse_args()
  if not arguments.ledger.exists():
    print(f"[중단] 원장을 찾지 못했습니다: {arguments.ledger}")
    print("       outputs/**는 gitignore입니다 — 설계서 14 14절의 표가 정본입니다.")
    return 1
  report(loadLedger(arguments.ledger))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
