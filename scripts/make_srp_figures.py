"""발표·Short Research Paper용 그림 생성 (설계서 04 8절 · M5 블록 5).

이 스크립트는 **모델을 다시 학습하지 않는다.** 아래 숫자는 전부 이미 커밋된
노트북 출력과 `outputs/submission_ledger_draft.csv`에서 옮긴 값이며, 출처를 각
상수 위에 적어 두었다. 노트북 16·19·20·21·22를 재실행하지 않는 것이 M5 블록 5의
전제다 — 커밋된 출력이 기록이다.

실행:
  python scripts/make_srp_figures.py

산출:
  reports/figures/srp/fig1_submission_trajectory.png
  reports/figures/srp/fig2_candidate_deltas.png
  reports/figures/srp/fig3_component_decomposition.png
  reports/figures/srp/fig4_transfer_rate.png
  reports/figures/srp/fig5_ficr_step.png
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures" / "srp"

# 잡음 척도. 노트북 17·18 실측이며 M5 블록 5에서 재측정하지 않는다.
SIGMA_PAIRED = 0.00211
SIGMA_SEED = 0.001741
RANK_THRESHOLD = 0.0036

# 2025 Public에서 **직접 잰** 시드 잡음. S3·S10·S11(seed 42·43·44)의 표본 sd다.
# 설계서 14 14.2절 · scripts/analyze_public_transfer.py가 원장에서 재계산한다.
# 위의 SIGMA_SEED(로컬 아홉 fold)와는 다른 양이므로 덮어쓰지 않고 따로 둔다.
SIGMA_SEED_PUBLIC = 0.0019635

# 색상 — 사이클별로 고정한다. 그림 사이에서 같은 사이클이 같은 색이어야 읽힌다.
COLOR_M9 = "#c1442e"
COLOR_M4 = "#d98c1f"
COLOR_M5 = "#2f6f9f"
COLOR_M10 = "#6b6b6b"
COLOR_M12 = "#7b4fa0"
COLOR_M13 = "#0f8a8a"
COLOR_M14 = "#b8336a"
COLOR_ADOPTED = "#2e7d4f"


def configureFont():
  """한글 폰트를 고른다. 노트북 22와 같은 후보 순서를 쓴다."""
  installed = {font.name for font in font_manager.fontManager.ttflist}
  candidates = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "DejaVu Sans"]
  selected = next((name for name in candidates if name in installed), "DejaVu Sans")
  plt.rcParams["font.family"] = selected
  plt.rcParams["axes.unicode_minus"] = False
  plt.rcParams["figure.dpi"] = 120
  plt.rcParams["savefig.dpi"] = 150
  plt.rcParams["axes.grid"] = True
  plt.rcParams["grid.alpha"] = 0.25
  return selected


# ---------------------------------------------------------------------------
# 그림 1 — 제출 궤적
# 출처: outputs/submission_ledger_draft.csv (local holdout total · public_score)
# ---------------------------------------------------------------------------
SUBMISSIONS = [
  # (라벨, 설명, local, public, 성격)
  ("S1", "공식\nbaseline", 0.577743, 0.5883029124, "build"),
  ("S2", "+공간\n집계", 0.592485, 0.6063740475, "build"),
  ("S4", "+pooled\nLGBM", 0.605139, 0.6217364137, "build"),
  ("S3", "+보정\nbias_metric", 0.629675, 0.6408909597, "adopted"),
  ("S5", "wide\nM9", 0.628994, 0.6383775099, "probe"),
  ("S6", "P1c\nM4", 0.628582, 0.6381346434, "probe"),
  ("S7", "P1d\nM10", 0.629073, 0.6410887757, "probe"),
  ("S8", "cat\npooled", 0.628104, 0.6433288035, "final"),
  # 표기는 L1 — Consolas·고딕 모두에서 소문자 l 과 숫자 1 이 구분되지 않는다.
  # 실제 파라미터 값은 objective="l1"이고 그 리터럴은 그림 2의 라벨에만 적는다.
  ("S9", "L1\nM14", 0.636331, 0.6331498675, "final"),
  ("S10", "seed 43", 0.630103, 0.6401472793, "final"),
  ("S11", "seed 44", 0.628292, 0.6438584160, "final"),
  ("S12", "L1+mcs15\nM14", 0.637778, 0.6334591017, "final"),
]

BASELINE_PUBLIC = 0.6408909597


def figSubmissionTrajectory():
  local = [row[2] for row in SUBMISSIONS]
  public = [row[3] for row in SUBMISSIONS]
  x = np.arange(len(SUBMISSIONS))
  probeStart, finalStart = 3.5, 6.5

  fig, ax = plt.subplots(figsize=(13.0, 5.8))

  # 누적 개선 넷 · 전이 탐침 셋 · 마지막 다섯을 시각적으로 가른다.
  ax.axvspan(-0.5, probeStart, color="#f0f4f8", zorder=0)
  ax.axvspan(probeStart, finalStart, color="#faf6f0", zorder=0)
  ax.axvspan(finalStart, len(SUBMISSIONS) - 0.5, color="#f7f0f4", zorder=0)

  # 시드만 바꿔도 Public이 움직이는 폭. 이 띠 안의 상하는 정보가 아니다.
  ax.axhspan(BASELINE_PUBLIC - SIGMA_SEED_PUBLIC, BASELINE_PUBLIC + SIGMA_SEED_PUBLIC,
             xmin=0.30, color="#1f3f66", alpha=0.10, zorder=1,
             label=f"Public 시드 잡음 ±1σ (±{SIGMA_SEED_PUBLIC})")

  ax.plot(x[:4], local[:4], "o-", color=COLOR_ADOPTED, linewidth=2.2, markersize=7,
          label="로컬 holdout (F0)", zorder=3)
  ax.plot(x[:4], public[:4], "s-", color="#1f3f66", linewidth=2.2, markersize=7,
          label="Public (2025 40% 표본)", zorder=3)
  ax.plot(x[3:], local[3:], "o--", color=COLOR_ADOPTED, linewidth=1.3, markersize=7,
          alpha=0.8, zorder=3)
  ax.plot(x[3:], public[3:], "s--", color="#1f3f66", linewidth=1.3, markersize=7,
          alpha=0.8, zorder=3)

  # 값 라벨은 선 위에 얹히므로 흰 배경을 깔아 선이 글자를 가로지르지 않게 한다.
  labelBox = {"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.92}
  for index, (_, _, localValue, publicValue, kind) in enumerate(SUBMISSIONS):
    weight = "bold" if kind == "adopted" else "normal"
    # 마지막 다섯은 두 계열이 붙거나 뒤집혀 라벨이 겹친다. 위아래를 벌려 준다.
    publicOffset = 13 if publicValue >= localValue else -19
    localOffset = -19 if publicValue >= localValue else 13
    ax.annotate(f"{publicValue:.4f}", (index, publicValue), textcoords="offset points",
                xytext=(0, publicOffset), ha="center", fontsize=7.8, fontweight=weight,
                color="#1f3f66", bbox=labelBox, zorder=5)
    ax.annotate(f"{localValue:.4f}", (index, localValue), textcoords="offset points",
                xytext=(0, localOffset), ha="center", fontsize=7.8, fontweight=weight,
                color=COLOR_ADOPTED, bbox=labelBox, zorder=5)

  ax.set_xticks(x)
  ax.set_xticklabels([f"{row[0]}\n{row[1]}" for row in SUBMISSIONS], fontsize=8.8)
  ax.set_ylabel("total score = 0.5·(1-NMAE) + 0.5·FICR")
  ax.set_xlim(-0.6, len(SUBMISSIONS) - 0.4)
  ax.set_ylim(0.565, 0.662)
  ax.set_title("제출 궤적 열둘 — 누적 개선 넷 · 전이 탐침 셋 · 마지막 다섯", fontsize=13, pad=34)

  ax.text(1.5, 0.6565, "누적 개선 (M0→M8)  +0.0526", ha="center", fontsize=9.5,
          color="#1f3f66", fontweight="bold")
  ax.text(5.0, 0.6565, "전이 측정 (M9·M4·M10)", ha="center",
          fontsize=9.5, color="#8a5a1a", fontweight="bold")
  ax.text(9.5, 0.6565, "마지막 다섯 — 잡음 바닥 · 전이 (채택 아님)", ha="center",
          fontsize=9.5, color="#8a3a5f", fontweight="bold")

  # 이 그림의 요점 하나 — 로컬 최고 둘이 Public 최저 둘이다.
  ax.annotate("로컬 최고 둘이\nPublic 최저 둘이다",
              xy=(11, 0.6334591017), xytext=(9.1, 0.6135),
              fontsize=9, color=COLOR_M14, fontweight="bold", ha="center",
              arrowprops={"arrowstyle": "->", "color": COLOR_M14, "linewidth": 1.2})

  ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=False, fontsize=9)
  fig.tight_layout()
  return fig, "fig1_submission_trajectory.png"


# ---------------------------------------------------------------------------
# 그림 2 — 사전 등록 후보 여덟의 Δ(total)
# 출처: 설계서 07 12.1절 · 08 6절 결과 대조 · 09 13.2절 · 10 12.3절
# ---------------------------------------------------------------------------
# 부호 표기 — M11까지는 `Δ(total)`의 아홉 fold 양수 개수다. M12 이후 조건이 성분별로
# 갈렸으므로 M14 세 arm은 B1(`Δ(FICR)`)의 개수를 적는다. 그림 안에 그 뜻을 명시한다.
CANDIDATES_NEAR = [
  ("M9 · wide 보정 그리드", -0.001493, "부호 4/9", COLOR_M9),
  ("M4 · P1a 전단·hub", -0.001851, "부호 1/9", COLOR_M4),
  ("M4 · P1b 밀도·풍력밀도", -0.001203, "부호 3/9", COLOR_M4),
  ("M4 · P1c source spread", -0.000692, "부호 3/9", COLOR_M4),
  ("M10 · P1d 합본", -0.000104, "부호 3/9", COLOR_M10),
  ("M5 · E1 시드 평균", +0.000298, "부호 5/9", COLOR_M5),
  ("M5 · E2 모델 평균", +0.000669, "부호 7/9", COLOR_M5),
  ("M5 · E3 계층 평균", +0.000494, "부호 7/9", COLOR_M5),
  ("M12 · C2 분위 회귀", +0.000189, "부호 6/9", COLOR_M12),
  ("M14 · L1 + leaves63", +0.001827, "B1 6/9", COLOR_M14),
  ("M14 · L1 (objective=\"l1\")", +0.002831, "B1 7/9", COLOR_M14),
  ("M14 · L1 + mcs15", +0.003091, "B1 6/9", COLOR_M14),
]

# 문턱에서 자릿수가 다른 셋. 같은 축에 그리면 나머지 열둘이 한 점으로 뭉친다.
CANDIDATES_FAR = [
  ("M13 · N1 soft-total", -0.007369, "B1 1/9", COLOR_M13),
  ("M13 · N2 + SCADA", -0.010289, "B1 2/9", COLOR_M13),
  ("M12 · C1 잔차 규모", -0.032245, "부호 0/9", COLOR_M12),
]


def drawCandidatePanel(ax, rows, xLimit, fontSize, showNoiseBand, labelAtZero=False):
  """`labelAtZero`는 막대가 축 왼쪽 끝까지 뻗어 라벨이 y축 글자를 덮을 때 쓴다."""
  values = [row[1] for row in rows]
  y = np.arange(len(rows))[::-1]

  if showNoiseBand:
    ax.axvspan(-SIGMA_PAIRED, SIGMA_PAIRED, color="#dfe6ec", zorder=0,
               label=f"paired 잡음 ±1σ (±{SIGMA_PAIRED})")
  ax.axvline(RANK_THRESHOLD, color="#333333", linestyle="--", linewidth=1.4,
             label=f"순위 문턱 ±{RANK_THRESHOLD}")
  ax.axvline(-RANK_THRESHOLD, color="#333333", linestyle="--", linewidth=1.4)
  ax.axvline(0.0, color="#666666", linewidth=1.0)

  ax.barh(y, values, color=[row[3] for row in rows], height=0.62, zorder=3)

  span = xLimit[1] - xLimit[0]
  for index, (_, value, tag, _color) in enumerate(rows):
    if labelAtZero:
      # 막대는 전부 음수다. 라벨을 0 오른쪽 여백에 세워 막대·축 글자와 떼어 놓는다.
      anchor, align = span * 0.012, "left"
    else:
      anchor = value + (span * 0.014 if value >= 0 else -span * 0.014)
      align = "left" if value >= 0 else "right"
    ax.text(anchor, y[index], f"{value:+.6f}   {tag}", va="center",
            ha=align, fontsize=fontSize, zorder=4)

  ax.set_yticks(y)
  ax.set_yticklabels([row[0] for row in rows], fontsize=fontSize + 0.7)
  ax.set_xlim(*xLimit)


def figCandidateDeltas():
  fig, (axNear, axFar) = plt.subplots(
    1, 2, figsize=(13.4, 5.6), gridspec_kw={"width_ratios": [1.95, 1.0]})

  drawCandidatePanel(axNear, CANDIDATES_NEAR, (-0.0042, 0.0042), 8.6, True)
  axNear.set_xlabel("Δ(total) — 아홉 fold 평균 (통제군 대비)")
  axNear.set_title("문턱 부근 열둘 — 가장 가까이 간 것이 문턱의 0.86배", fontsize=11.5)
  axNear.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.4)

  drawCandidatePanel(axFar, CANDIDATES_FAR, (-0.037, 0.018), 8.6, False, labelAtZero=True)
  axFar.set_xlabel("Δ(total) — 같은 축, 자릿수가 다르다")
  axFar.set_title("문턱 밖 셋 — 시퀀스망과 조건부 규칙", fontsize=11.5)

  fig.suptitle("사전 등록한 후보 열다섯 — 하나도 순위 문턱에 닿지 않았다", fontsize=13.5)
  fig.text(0.5, 0.005,
           "부호 = Δ(total) 아홉 fold 양수 개수. M12 이후 조건이 성분별로 갈려 "
           "M13·M14는 B1(Δ(FICR)) 개수를 적었다.",
           ha="center", fontsize=8.2, color="#5b6672")
  fig.tight_layout(rect=(0, 0.035, 1, 0.94))
  return fig, "fig2_candidate_deltas.png"


# ---------------------------------------------------------------------------
# 그림 3 — 성분 분해. 세 사이클이 서로 다른 방식으로 졌다
# 출처: 설계서 07 12.4절 · 08 6절 손실 분해표 · 10 12.3절
# ---------------------------------------------------------------------------
COMPONENTS = [
  # (라벨, Δ(1-NMAE), Δ(FICR), 색, 라벨 오프셋 pt, 가로 정렬)
  ("M9 wide", -0.003823, +0.000838, COLOR_M9, (13, 7), "left"),
  ("M4 P1a", -0.000529, -0.003173, COLOR_M4, (13, 7), "left"),
  ("M4 P1b", -0.000325, -0.002081, COLOR_M4, (13, 7), "left"),
  ("M4 P1c", -0.000081, -0.001304, COLOR_M4, (13, 7), "left"),
  # E1은 오른쪽에 E2 마커가 붙어 있어 라벨을 왼쪽 아래로 뺀다.
  ("M5 E1", +0.000481, +0.000116, COLOR_M5, (-13, -6), "right"),
  ("M5 E2", +0.001111, +0.000227, COLOR_M5, (13, 7), "left"),
  ("M5 E3", +0.001243, -0.000256, COLOR_M5, (13, -3), "left"),
]


def figComponentDecomposition():
  fig, ax = plt.subplots(figsize=(9.6, 6.4))

  limit = 0.0045
  grid = np.linspace(-limit, limit, 2)
  ax.plot(grid, -grid, color="#999999", linestyle=":", linewidth=1.3,
          label="Δ(total) = 0  (두 성분이 상쇄)")
  ax.axhline(0.0, color="#bbbbbb", linewidth=0.9)
  ax.axvline(0.0, color="#bbbbbb", linewidth=0.9)

  seen = set()
  for label, deltaNmae, deltaFicr, color, offset, align in COMPONENTS:
    cycle = label.split()[0]
    legendLabel = None
    if cycle not in seen:
      seen.add(cycle)
      legendLabel = {"M9": "M9 보정 그리드", "M4": "M4 물리·공간 피처", "M5": "M5 앙상블"}[cycle]
    ax.scatter(deltaNmae, deltaFicr, s=150, color=color, zorder=3,
               edgecolor="white", linewidth=1.2, label=legendLabel)
    ax.annotate(label, (deltaNmae, deltaFicr), textcoords="offset points",
                xytext=offset, ha=align, fontsize=9.5, zorder=4)

  ax.text(-0.0043, 0.0027, "1-NMAE를 팔아\nFICR을 산다", fontsize=9, color=COLOR_M9,
          ha="left", va="top", alpha=0.85)
  ax.text(-0.0035, -0.0035, "둘 다 잃는다", fontsize=9, color=COLOR_M4,
          ha="left", va="bottom", alpha=0.85)
  ax.text(0.0033, 0.0035, "둘 다 얻는다\n(빈 사분면)", fontsize=9, color="#999999",
          ha="right", va="top", alpha=0.85)

  ax.set_xlim(-0.0045, 0.0038)
  ax.set_ylim(-0.0042, 0.0042)
  ax.set_xlabel("Δ(1-NMAE) — 아홉 fold 평균  ·  매끄러운 성분")
  ax.set_ylabel("Δ(FICR) — 아홉 fold 평균  ·  계단 성분")
  ax.set_title("지는 방식이 사이클마다 다르다 — 그래서 조건도 성분별로 걸어야 한다",
               fontsize=12.5, pad=14)
  ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
  fig.tight_layout()
  return fig, "fig3_component_decomposition.png"


# ---------------------------------------------------------------------------
# 그림 4 — 전이율. 로컬에서 작은 것은 2025에서도 작다
# 출처: 설계서 09 16.2절
# ---------------------------------------------------------------------------
TRANSFERS = [
  ("S5 · wide", -0.001493, -0.0025134, 0.00448),
  ("S6 · P1c", -0.000692, -0.0027563, 0.00422),
  ("S7 · P1d", -0.000104, +0.0001978, 0.00422),
]


def figTransferRate():
  fig, ax = plt.subplots(figsize=(9.6, 6.0))

  # 잡음 밴드는 세로(로컬 축), 증폭선은 가로(Public 축)다. 둘 다 음영으로 깔면
  # 서로를 덮어 읽히지 않으므로 증폭선은 파선으로만 긋는다.
  amplification = 0.00448
  ax.axvspan(-SIGMA_PAIRED, SIGMA_PAIRED, color="#f2ece4", zorder=0,
             label=f"로컬 paired 잡음 ±1σ (±{SIGMA_PAIRED})")
  ax.axhline(amplification, color="#8a2f2f", linestyle="--", linewidth=1.4,
             label=f"증폭선 ±{amplification}")
  ax.axhline(-amplification, color="#8a2f2f", linestyle="--", linewidth=1.4)
  ax.axhline(0.0, color="#bbbbbb", linewidth=0.9)
  ax.axvline(0.0, color="#bbbbbb", linewidth=0.9)

  grid = np.linspace(-0.003, 0.003, 2)
  ax.plot(grid, grid, color="#999999", linestyle=":", linewidth=1.3, label="전이율 1.0")

  labelBox = {"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.92}
  for label, deltaLocal, deltaPublic, _ in TRANSFERS:
    ax.scatter(deltaLocal, deltaPublic, s=160, color=COLOR_M10, zorder=3,
               edgecolor="white", linewidth=1.2)
    ax.annotate(label, (deltaLocal, deltaPublic), textcoords="offset points",
                xytext=(12, 9), fontsize=10, bbox=labelBox, zorder=4)

  ax.text(0.0, 0.0047, "이 위로 올라온 점이 없다 = 증폭이 아니다", ha="center",
          va="bottom", fontsize=9, color="#8a2f2f")

  ax.annotate("S7이 Public에서 S3를 이겼다\n= +0.000198 = 0.094σ\n증폭선의 4.7%",
              xy=(-0.000104, 0.0001978), xytext=(0.00055, 0.0026),
              fontsize=9, color="#8a2f2f",
              arrowprops={"arrowstyle": "->", "color": "#8a2f2f", "linewidth": 1.2})

  ax.set_xlim(-0.0026, 0.0026)
  ax.set_ylim(-0.0058, 0.0062)
  ax.set_xlabel("Δlocal — 아홉 fold 평균 (S3 대비)")
  ax.set_ylabel("ΔPublic — 2025 40% 표본 (S3 대비)")
  ax.set_title("전이율 측정 — 셋 다 증폭이 아니다", fontsize=13, pad=14)
  ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
  fig.tight_layout()
  return fig, "fig4_transfer_rate.png"


# ---------------------------------------------------------------------------
# 그림 5 — FICR 단가 계단. 왜 앙상블의 기전이 total의 절반에서 멈췄는가
# 출처: src/baram/metrics.py의 np.select([<=0.06, <=0.08], [4.0, 3.0], 0.0)
# ---------------------------------------------------------------------------
def figFicrStep():
  fig, (axLeft, axRight) = plt.subplots(1, 2, figsize=(11.5, 4.8),
                                        gridspec_kw={"width_ratios": [1.15, 1.0]})

  errorRate = np.linspace(0.0, 0.14, 1400)
  unitPrice = np.select([errorRate <= 0.06, errorRate <= 0.08], [4.0, 3.0], default=0.0)

  axLeft.step(errorRate, unitPrice, where="post", color="#1f3f66", linewidth=2.4)
  axLeft.fill_between(errorRate, 0, unitPrice, step="post", color="#1f3f66", alpha=0.10)
  axLeft.axvline(0.06, color=COLOR_M9, linestyle="--", linewidth=1.3)
  axLeft.axvline(0.08, color=COLOR_M9, linestyle="--", linewidth=1.3)
  # 파선 위에 글자가 얹히지 않도록 좌우로 뺀다.
  axLeft.text(0.0585, 4.32, "6%", ha="right", fontsize=10, color=COLOR_M9)
  axLeft.text(0.0815, 4.32, "8%", ha="left", fontsize=10, color=COLOR_M9)
  axLeft.set_xlim(0.0, 0.14)
  axLeft.set_ylim(0.0, 4.8)
  axLeft.set_xlabel("|예측 - 실측| / 설비용량")
  axLeft.set_ylabel("정산 단가")
  axLeft.set_title("FICR은 계단이다 — 단가가 4 · 3 · 0으로 뚝 떨어진다", fontsize=11.5)

  # 오른쪽: 앙상블이 실제로 만든 오차 축소가 계단 경계에서 얼마나 되는가.
  # 예시 스케일 — E2의 Δ(1-NMAE) = +0.001111은 오차율을 0.001111만큼 당긴다.
  shift = 0.001111
  band = np.linspace(0.055, 0.065, 400)
  axRight.axvline(0.06, color=COLOR_M9, linestyle="--", linewidth=1.3, label="6% 경계")
  axRight.axvspan(0.06, 0.06 + shift, color=COLOR_M5, alpha=0.30,
                  label=f"E2가 당긴 폭 {shift:.6f}")
  axRight.plot(band, np.select([band <= 0.06], [4.0], default=3.0), color="#1f3f66",
               linewidth=2.2, drawstyle="steps-post")
  axRight.annotate("이 폭 안에 있던 행만\n단가 3 → 4로 올라온다",
                   xy=(0.06 + shift / 2, 3.55), xytext=(0.0617, 3.95),
                   fontsize=9, color="#1f3f66", ha="left",
                   arrowprops={"arrowstyle": "->", "color": "#1f3f66", "linewidth": 1.1})
  axRight.set_xlim(0.055, 0.065)
  axRight.set_ylim(2.6, 4.4)
  axRight.set_xlabel("|예측 - 실측| / 설비용량 (6% 경계 부근 확대)")
  axRight.set_ylabel("정산 단가")
  axRight.set_title("경계를 건너오는 행만 FICR에 반영된다", fontsize=11.5)
  axRight.legend(loc="upper left", bbox_to_anchor=(0.02, -0.22), frameon=False,
                 fontsize=9, ncol=1)

  fig.suptitle("앙상블 기전이 total의 절반에서 멈춘 이유", fontsize=13, y=1.00)
  fig.tight_layout(rect=(0, 0.10, 1, 0.97))
  return fig, "fig5_ficr_step.png"


# ---------------------------------------------------------------------------
# 그림 6 — Public 잡음 바닥과 전이 반전
# 출처: 설계서 14 14.2·14.4·14.5·14.6절 · scripts/analyze_public_transfer.py
# ---------------------------------------------------------------------------
# (라벨, |ΔPublic|, 색, 시드 변경인가)
SWINGS = [
  ("S11 · 시드 44 (무효 변경)", 0.0029675, COLOR_M14, True),
  ("S6 · 피처 550→558", 0.0027563, COLOR_M4, False),
  ("S5 · 보정 narrow→wide", 0.0025134, COLOR_M9, False),
  ("S8 · 모델 cat_pooled", 0.0024378, COLOR_M5, False),
  ("S10 · 시드 43 (무효 변경)", 0.0007434, COLOR_M14, True),
  ("S7 · 피처 550→621", 0.0001978, COLOR_M10, False),
]

# (라벨, 등록 Δlocal, ΔPublic, 색, 라벨 오프셋 pt, 가로 정렬)
JUDGED = [
  ("S5 wide", -0.001493, -0.0025134, COLOR_M9, (-11, 8), "right"),
  ("S6 P1c", -0.000692, -0.0027563, COLOR_M4, (10, -14), "left"),
  ("S7 P1d", -0.000104, +0.0001978, COLOR_M10, (-10, 9), "right"),
  ("S8 cat", +0.000294, +0.0024378, COLOR_M5, (11, 4), "left"),
  ("S9 L1", +0.002831, -0.0077408, COLOR_M14, (-9, -15), "right"),
  ("S12 L1+mcs15", +0.003091, -0.0074316, COLOR_M14, (9, 7), "left"),
]

# 시드만 바꾼 둘은 정의상 Δlocal 축이 0이다 — 잡음 그 자체다.
# (라벨, x, y, 라벨 오프셋 pt, 가로 정렬)
SEED_ONLY = [
  ("S10", 0.0, -0.0007434, (11, -3), "left"),
  ("S11", 0.0, +0.0029675, (-11, -3), "right"),
]


def figPublicNoiseFloor():
  fig, (axLeft, axRight) = plt.subplots(
    1, 2, figsize=(13.4, 5.9), gridspec_kw={"width_ratios": [1.0, 1.12]})

  # --- 왼쪽: 시드 변경이 실제 축들보다 크게 움직였다 ---
  y = np.arange(len(SWINGS))[::-1]
  axLeft.axvspan(0.0, SIGMA_SEED_PUBLIC, color="#dfe6ec", zorder=0,
                 label=f"Public 시드 잡음 1σ ({SIGMA_SEED_PUBLIC})")
  axLeft.barh(y, [row[1] for row in SWINGS],
              color=[row[2] for row in SWINGS], height=0.6, zorder=3,
              hatch=["//" if row[3] else "" for row in SWINGS],
              edgecolor="white", linewidth=0.8)
  for index, row in enumerate(SWINGS):
    axLeft.text(row[1] + 0.00008, y[index], f"{row[1]:.7f}", va="center",
                ha="left", fontsize=8.6, zorder=4,
                fontweight="bold" if row[3] else "normal")
  axLeft.set_yticks(y)
  axLeft.set_yticklabels([row[0] for row in SWINGS], fontsize=9)
  axLeft.set_xlim(0.0, 0.0042)
  axLeft.set_xlabel("|ΔPublic| — S3 대비 절대 크기")
  axLeft.set_title("빗금 = 아무것도 바꾸지 않은 변경\n그것이 네 축 전부보다 크게 움직였다",
                   fontsize=11.5)
  axLeft.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.4)

  # --- 오른쪽: 등록된 증폭선 봉투와 반전 ---
  grid = np.linspace(-0.0038, 0.0038, 400)
  envelope = np.maximum(3 * np.abs(grid), 2 * SIGMA_PAIRED)
  axRight.fill_between(grid, -envelope, envelope, color="#eef2f6", zorder=0,
                       label="등록 증폭선 max(3·|Δlocal|, 0.00422)")
  axRight.plot(grid, envelope, color="#8a2f2f", linestyle="--", linewidth=1.3)
  axRight.plot(grid, -envelope, color="#8a2f2f", linestyle="--", linewidth=1.3)
  axRight.axhline(0.0, color="#bbbbbb", linewidth=0.9)
  axRight.axvline(0.0, color="#bbbbbb", linewidth=0.9)
  axRight.plot(grid, grid, color="#999999", linestyle=":", linewidth=1.2,
               label="전이율 1.0")

  # 시드만 바꾼 둘은 Δlocal = 0 위에 세로로 앉는다. 이 세로 산포가 잡음 바닥이다.
  axRight.scatter([row[1] for row in SEED_ONLY], [row[2] for row in SEED_ONLY],
                  s=120, facecolor="white", edgecolor=COLOR_M14, linewidth=2.0,
                  zorder=4, label="시드만 바꾼 둘 (Δlocal = 0)")
  # 이 세로 간격이 잡음 바닥이다 — 화살표로 직접 재 보인다.
  axRight.annotate("", xy=(-0.00055, SEED_ONLY[0][2]), xytext=(-0.00055, SEED_ONLY[1][2]),
                   arrowprops={"arrowstyle": "<->", "color": COLOR_M14, "linewidth": 1.3})
  axRight.text(-0.00070, 0.0022, "시드만으로\n벌어진 폭", ha="right", va="center",
               fontsize=8.6, color=COLOR_M14, fontweight="bold")
  for label, seedX, seedY, offset, align in SEED_ONLY:
    axRight.annotate(label, (seedX, seedY), textcoords="offset points",
                     xytext=offset, ha=align, fontsize=8.8, color=COLOR_M14, zorder=6)

  labelBox = {"facecolor": "white", "edgecolor": "none", "pad": 1.1, "alpha": 0.9}
  for label, deltaLocal, deltaPublic, color, offset, align in JUDGED:
    axRight.scatter(deltaLocal, deltaPublic, s=150, color=color, zorder=5,
                    edgecolor="white", linewidth=1.2)
    axRight.annotate(label, (deltaLocal, deltaPublic), textcoords="offset points",
                     xytext=offset, ha=align, fontsize=9, bbox=labelBox, zorder=6)

  axRight.annotate("로컬에서 가장 크게 이긴 둘이\nPublic에서 가장 크게 졌다\n"
                   "— 그래도 봉투 안이다",
                   xy=(0.002560, -0.00800), xytext=(-0.00355, -0.01045),
                   fontsize=8.8, color=COLOR_M14, fontweight="bold", ha="left",
                   arrowprops={"arrowstyle": "->", "color": COLOR_M14, "linewidth": 1.2})

  axRight.set_xlim(-0.0038, 0.0038)
  axRight.set_ylim(-0.0115, 0.0115)
  axRight.set_xlabel("등록된 Δlocal (S3 대비)")
  axRight.set_ylabel("ΔPublic — 2025 40% 표본 (S3 대비)")
  axRight.set_title("여섯 판정 전부 봉투 안 — 증폭 0건", fontsize=11.5)
  axRight.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.2)

  fig.suptitle("Public 잡음 바닥의 첫 실측 — 시드 셋이 분모를 만들었다", fontsize=13.5)
  fig.tight_layout(rect=(0, 0, 1, 0.94))
  return fig, "fig6_public_noise_floor.png"


def main():
  selectedFont = configureFont()
  OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

  builders = [
    figSubmissionTrajectory,
    figCandidateDeltas,
    figComponentDecomposition,
    figTransferRate,
    figFicrStep,
    figPublicNoiseFloor,
  ]

  print(f"한글 폰트: {selectedFont}")
  for builder in builders:
    figure, filename = builder()
    target = OUTPUT_DIR / filename
    figure.savefig(target, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"저장: {target.relative_to(OUTPUT_DIR.parents[2])}")


if __name__ == "__main__":
  main()
