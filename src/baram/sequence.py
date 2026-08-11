"""시퀀스 신경망과 SCADA 보조 타깃 — M13 (설계서 13).

**왜 별도 모듈인가.** `gbm.py`·`decision.py`는 시각마다 독립인 행을 다룬다. M13이
겨냥하는 것은 그 반대다 — 한 예보 발표가 정확히 24시간 블록 하나이고(설계서 13 1.1절),
블록 내부의 램프·지속성 구조는 행 단위 모델이 **구조적으로** 볼 수 없다. 행이 아니라
블록이 표본 단위가 되면 조립·손실·학습이 전부 달라지므로 기존 모듈에 끼워 넣지 않는다.

**이 모듈이 코드로 못 박는 계약은 다섯이다.**

1. **블록 경계는 assert가 지킨다.** 피처 행렬에는 시각 컬럼이 없다
   (`feature_pipeline._assemble_matrix()`가 `forecast_kst_dtm`을 drop한다). 행의 정체성은
   호출자가 넘긴 `time_index`의 위치 순서 하나에 걸려 있고, 중간에 정렬·필터가 하나
   끼면 24시간 블록이 **조용히** 어긋난다. `build_block_layout()`이 블록마다 시작 01시 ·
   끝 00시 · span 23시간 · 24행을 검사한다 (설계서 13 3.3절).

2. **손실은 공식 산식의 soft 판 그대로다.** `π`를 두 지시함수의 합으로 **정확히**
   분해한 뒤 각각을 로지스틱으로 바꾼다(설계서 13 2.2절). `L_total = 0.5 − (total의
   soft 판)`이므로 최소화가 총점 최대화와 문자 그대로 같다. `FICR` 단독이나 가중 변형을
   쓰지 않는다 — 노트북 16 Decision Box ㉘와 같은 이유다.

3. **보고·판정용 `FICR`·`NMAE`·`total`은 언제나 `metrics.py`의 계단으로 낸다.**
   soft-`π`는 손실 전용이고 채점 경로에 닿지 않는다. 두 경로가 섞이면 설계서 12
   10.10절의 단위 버그와 같은 종류가 된다.

4. **모듈 생성 순서는 공유 몸통 → 주 헤드 → arm 고유 헤드다.** `torch.manual_seed(42)`
   하나로 초기화를 잡는 설계에서 arm이 모듈을 하나 더 만들면 그 시점 이후의 난수 소비가
   밀려 공유 파라미터의 초기값이 갈릴 수 있고, 그러면 `N2 − N1`이 SCADA 효과가 아니라
   시드 차이를 싣는다. `shared_state_hash()`가 그것을 값으로 확인한다 (설계서 13 3.2절).

5. **SCADA는 입력이 아니라 손실의 타깃이다.** 평가 기간 SCADA는 제공되지 않고
   금지된다(`data_description.md:261`). 보조 헤드가 공유 몸통에서 **병렬로** 갈라지므로
   주 헤드의 계산 그래프에 SCADA가 들어올 경로가 애초에 없고, 그 사실을
   `assert_aux_head_isolated()`가 "보조 헤드를 떼도 주 헤드 출력이 비트 동일한가"로
   검사한다 (설계서 13 4.5절 게이트 ④).

**하이퍼파라미터는 고정값이다.** 값은 설계서 13 커밋 시점에 고정되며 fold 점수를 보고
조정하지 않는다 — `tests/test_sequence.py`가 리터럴로 못 박는다.

**`torch`는 이 모듈에서만 쓴다.** 다른 `baram` 모듈은 이 파일을 import하지 않으므로
torch가 없는 환경에서도 나머지 경로는 그대로 돈다.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
import hashlib
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from baram.calibration import FICR_TIER_EDGES
from baram.calibration import FICR_TIER_PRICES
from baram.metrics import CAPACITY_KWH
from baram.metrics import EVALUATION_RATIO
from baram.metrics import TARGET_COLS


# --------------------------------------------------------------------------------------
# 사전 등록 상수 (설계서 13 2.3·3.2·3.4·5.6절) — 결과를 보고 고치지 않는다
# --------------------------------------------------------------------------------------

# 한 예보 발표가 덮는 시각 수. D−1 13:00 발표 → D 01:00 ~ D+1 00:00 (span 정확히 23시간).
BLOCK_HOURS = 24

# 망·최적화. 설계서 13 3.2절의 표를 그대로 옮긴 것이며 fold 점수로 조정하지 않는다.
SEQUENCE_PARAMS = {
  "projection": 128,
  "hidden": 128,
  "layers": 2,
  "dropout": 0.1,
  "epochs": 400,
  "learning_rate": 3e-3,
  "weight_decay": 1e-2,
}

# soft-`π`의 온도. 설계서 13 2.3절 — F0 통제군 오차 분포에서 기울기가 점수 지분
# `36.24%`에 닿으면서 세 밴드 대비를 유지하는 값이다. **어닐링하지 않는다.**
SOFT_TAU = 0.01

# SCADA 보조 손실의 가중. 설계서 13 3.4절 — 보조 항을 주 손실의 소수 지분에 둔다.
AUX_WEIGHT = 0.3

SEQUENCE_SEED = 42

# 재현 게이트가 검사하는 실행 환경 (설계서 13 5.6절). **스레드 16 vs 22가 `3.199e-4`를
# 낸다** — 요구선 `0.0001741`의 `1.84`배다. 고정하지 않으면 그것만으로 게이트가 깨진다.
TORCH_THREADS = 16
TORCH_VERSION = "2.9.1+cpu"

# 조건 A ㉯의 요구선과 목표 (설계서 13 5.6절).
EPSILON_REPRO_LIMIT = 0.0001741

# 학습 곡선의 하드 `total`을 재는 주기. 매 에폭 eval forward를 하나 더 돌리면 3%가
# 그냥 나가고, 곡선의 용도는 수렴 확인이라 10에폭 해상도면 충분하다.
EVAL_EVERY = 10

# 단위 게이트(설계서 13 4.5절 ①)가 허용하는 평균 이용률 범위.
UTILISATION_RANGE = (0.05, 0.95)

# SCADA 스케일 게이트(게이트 ③)가 허용하는 합계비 범위와 사전 등록 실측값.
SCADA_RATIO_RANGE = (0.95, 1.05)
SCADA_REGISTERED_RATIO = {
  "kpx_group_1": 1.0117,
  "kpx_group_2": 1.0084,
  "kpx_group_3": 0.9965,
}

# 등록된 파라미터 수 (설계서 13 3.2절). 망 동일성 게이트(⑤)가 대조한다.
PARAMETER_COUNTS = {"N1": 730_755, "N2": 735_124, "D1": 730_755, "D2": 737_694}

# 공유 몸통의 모듈 이름. 게이트 ⑤가 이 접두사의 파라미터만 해시한다.
SHARED_MODULE_NAMES = ("projection", "lstm")


@dataclass(frozen=True)
class ArmSpec:
  """arm 하나의 사전 등록 정의. 손실과 헤드 형상이 arm을 완전히 결정한다."""

  key: str
  name: str
  loss: str
  main_outputs: int
  aux_outputs: int = 0
  candidate: bool = False
  label: str = ""


# 후보 둘과 학습이 필요한 진단 arm 둘. **D3는 여기 없다** — D1 예측에 통제군의 창별 `b`를
# 얹을 뿐이라 추가 학습이 0회다(설계서 13 3.5절).
ARM_SPECS = {
  "N1": ArmSpec("N1", "seq_soft_total", "soft_total", 3, 0, True, "N1 soft-total"),
  "N2": ArmSpec("N2", "seq_soft_total_scada", "soft_total", 3, 17, True, "N2 soft-total+SCADA"),
  "D1": ArmSpec("D1", "seq_l1", "l1", 3, 0, False, "D1 L1 (진단)"),
  "D2": ArmSpec("D2", "seq_quantile_rule", "pinball", 30, 0, False, "D2 분위+규칙 (진단)"),
}

TRAINED_ARMS = ("N1", "N2", "D1", "D2")


# --------------------------------------------------------------------------------------
# SCADA 보조 타깃 (설계서 13 3.4절)
# --------------------------------------------------------------------------------------

SCADA_SLOTS_PER_HOUR = 6
# 극단 스파이크. `|값| > 10,000`인 셀은 **결측 처리**한다(제거 아님) — 그대로 두면 시간
# 집계 상관이 `0.001`로 무너진다.
SCADA_SPIKE_LIMIT = 10_000.0
# 터빈 정격 시간 에너지. 라벨과 같은 capacity factor 공간으로 옮기는 나눗수다.
SCADA_RATED_KWH = {"vestas": 3_600.0, "unison": 4_200.0}

SCADA_TURBINES = tuple(
  [f"vestas_wtg{index:02d}" for index in range(1, 13)]
  + [f"unison_wtg{index:02d}" for index in range(1, 6)]
)
# 터빈-그룹 매핑 (`info.xlsx`). 보조 헤드는 17채널 전부를 항상 내고 손실만 유효 셀에
# 건다 — 그룹 슬라이스가 아니라 마스크다.
SCADA_GROUP_OF = {
  **{f"vestas_wtg{index:02d}": "kpx_group_1" for index in range(1, 7)},
  **{f"vestas_wtg{index:02d}": "kpx_group_2" for index in range(7, 13)},
  **{f"unison_wtg{index:02d}": "kpx_group_3" for index in range(1, 6)},
}
SCADA_CHANNELS = len(SCADA_TURBINES)


def _vendor_of(turbine):
  return turbine.split("_")[0]


def load_scada_hourly(vestas, unison):
  """10분 SCADA 두 벤더를 시간 capacity factor `(시간, 17)`로 집계한다.

  처리 넷을 결과 이전에 고정한 대로 집행한다 (설계서 13 3.4절).

  - **시간 규약**: `hour_end = floor(t − 1초) + 1시간`. SCADA `kst_dtm`이 라벨과 같은
    **구간 종료** 규약이라 구간 시작으로 두면 상관이 `0.9998`에서 `0.9654`로 떨어진다.
  - **스파이크**: `|값| > 10,000`인 셀을 결측 처리한다.
  - **음수**: 그대로 둔다. vestas power의 `16.75%`가 음수이고 대부분 `−1`~`−13`의 정상
    소전력 소비다. 지우면 저풍속 감독 신호를 5분의 1 잃는다.
  - **부분 시간**: 6슬롯이 전부 있어야 그 시간을 유효로 본다. 일부만 더하면 합계가
    구조적으로 낮아져 보조 타깃이 조용히 편향된다.

  풍향·풍속은 쓰지 않는다 — 벤더별 규약이 다르고(vestas `[0,360)` · unison
  `[−180,+180]`) 보조 타깃은 power만 쓴다.
  """
  parts = []
  for frame in (vestas, unison):
    if "kst_dtm" not in frame.columns:
      raise ValueError("SCADA 프레임에 kst_dtm이 없습니다")
    times = pd.to_datetime(frame["kst_dtm"])
    hourEnd = (times - pd.Timedelta(seconds=1)).dt.floor("h") + pd.Timedelta(hours=1)
    powerColumns = [
      f"{turbine}_power_kw10m"
      for turbine in SCADA_TURBINES
      if f"{turbine}_power_kw10m" in frame.columns
    ]
    if not powerColumns:
      raise ValueError("SCADA 프레임에 power 컬럼이 없습니다")
    block = frame[powerColumns].astype(float)
    block = block.mask(block.abs() > SCADA_SPIKE_LIMIT)
    block = block.set_axis(
      [column.removesuffix("_power_kw10m") for column in powerColumns], axis="columns"
    )
    block.insert(0, "hour_end", hourEnd.to_numpy())
    grouped = block.groupby("hour_end", sort=True)
    summed = grouped.sum(min_count=SCADA_SLOTS_PER_HOUR)
    counts = grouped.count()
    parts.append(summed.mask(counts < SCADA_SLOTS_PER_HOUR))

  hourly = pd.concat(parts, axis=1).sort_index()
  missing = [turbine for turbine in SCADA_TURBINES if turbine not in hourly.columns]
  if missing:
    raise ValueError(f"SCADA 집계에 없는 터빈: {missing}")
  hourly = hourly[list(SCADA_TURBINES)]
  for turbine in SCADA_TURBINES:
    hourly[turbine] = hourly[turbine] / SCADA_RATED_KWH[_vendor_of(turbine)]
  hourly.index.name = "kst_dtm"
  return hourly


def scada_group_energy(hourly):
  """시간 capacity factor `(시간, 17)` → 그룹 시간 에너지 `(시간, 3)` kWh.

  그룹 멤버 중 한 터빈이라도 결측이면 그 그룹-시간은 NaN이다 — 부분 합은 라벨과의
  합계비를 구조적으로 낮춘다.
  """
  energy = pd.DataFrame(index=hourly.index)
  for column in TARGET_COLS:
    members = [turbine for turbine in SCADA_TURBINES if SCADA_GROUP_OF[turbine] == column]
    block = pd.concat(
      [hourly[turbine] * SCADA_RATED_KWH[_vendor_of(turbine)] for turbine in members], axis=1
    )
    energy[column] = block.sum(axis=1).mask(block.isna().any(axis=1))
  return energy


def scada_scale_ratios(hourly, labels):
  """그룹별 합계비 = `Σ SCADA 시간 에너지 / Σ 라벨`. 게이트 ③의 입력이다.

  `power_kw10m`이 kWh라는 것은 명세에 없다 — `data_description.md:230`은 "원천 컬럼명
  기준 단위는 `kW10m`"이라고만 적는다. kWh 해석은 **라벨과의 합계비로 실증한 것**이고,
  이 함수가 그 실증을 재현 가능한 계산으로 남긴다 (설계서 13 3.4절 각주).
  """
  energy = scada_group_energy(hourly)
  frame = labels.set_index(pd.DatetimeIndex(pd.to_datetime(labels["kst_dtm"])))
  ratios = {}
  for column in TARGET_COLS:
    paired = pd.concat(
      [energy[column].rename("scada"), frame[column].rename("label")], axis=1, join="inner"
    ).dropna()
    if paired.empty:
      continue
    ratios[column] = float(paired["scada"].sum() / paired["label"].sum())
  if not ratios:
    raise ValueError("SCADA와 라벨이 함께 있는 시간이 없습니다")
  return ratios


# --------------------------------------------------------------------------------------
# 블록 조립 (설계서 13 3.3절)
# --------------------------------------------------------------------------------------


def block_start_of(moment):
  """그 시각이 속한 24시간 블록의 시작(`01:00`).

  `D 01:00`~`D+1 00:00`이 한 블록이므로 한 시간 뒤로 민 뒤 날짜를 잘라 다시 `01:00`을
  더하면 두 끝이 같은 블록으로 간다.
  """
  shifted = pd.Timestamp(moment) - pd.Timedelta(hours=1)
  return shifted.normalize() + pd.Timedelta(hours=1)


def block_bounds(start, end):
  """`[start, end]`에 한 시각이라도 걸치는 블록 **전체**를 덮는 `(시작, 끝)`.

  **예측용 조립 경계를 블록 경계까지 넓히는 것이 설계서 13 결정 로그 15다.** 넓히지
  않으면 걸치는 블록의 구간 밖 시각이 전 컬럼 NaN으로 조립되고 imputer가 조용히 채운다.
  `build_window_design(predict_bounds=...)`에 그대로 넘기면 라벨 시간축과 weather slice가
  **함께** 넓어진다 — 어느 한쪽만 넓히는 것이 그 사고의 원인이다.

  누수가 아니다: 모델이 예측 시점에 소비하는 것은 예보 피처뿐이고 라벨이 아니며,
  걸치는 블록의 학습 구간 쪽 시각도 예보는 언제나 가용하다.
  """
  first = block_start_of(start)
  last = block_start_of(end) + pd.Timedelta(hours=BLOCK_HOURS - 1)
  if not first <= last:
    raise ValueError(f"블록 경계가 뒤집혔습니다: {first} ~ {last}")
  return (str(first), str(last))


@dataclass(frozen=True)
class BlockLayout:
  """시간축을 24시간 블록으로 접은 결과.

  `row_index`는 원본 프레임의 행 라벨을 **(블록, 블록 내 위치) 순서로** 재배열한 것이며,
  `stack_blocks()`·`flatten_blocks()`가 그 순서 하나에만 기댄다. 원본 프레임이 시간
  오름차순이 아니어도 되는 이유가 이것이고, 동시에 이 순서가 깨지면 전부 깨진다.
  """

  block_starts: pd.DatetimeIndex
  row_index: pd.Index
  dropped_starts: pd.DatetimeIndex
  dropped_rows: int

  @property
  def blocks(self):
    return int(len(self.block_starts))

  @property
  def rows(self):
    return int(len(self.row_index))


def build_block_layout(time_index, index=None, *, require_complete=False):
  """시간축을 완전 블록으로 접는다. 불완전 블록은 버리거나(기본) 예외로 막는다.

  - **학습 블록**: 24시각이 **전부** 학습 창 안에 있는 블록만 쓴다. 창마다 1~2블록이
    빠진다(예: `W_2022_2023` 730 → 729). 기본값 `require_complete=False`가 그것이다.
  - **예측 블록**: `block_bounds()`로 경계를 넓혔으므로 불완전 블록이 **하나도 없어야**
    한다. 남아 있으면 조립 경계가 안 넓혀진 것이므로 `require_complete=True`로 막는다.
    이것이 게이트 ②의 앞 절반이다.
  """
  times = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(time_index)), errors="raise"))
  rowIndex = pd.RangeIndex(len(times)) if index is None else pd.Index(index)
  if len(rowIndex) != len(times):
    raise ValueError(f"time_index({len(times)})와 index({len(rowIndex)})의 길이가 다릅니다")
  if len(times) == 0:
    raise ValueError("time_index가 비어 있습니다")
  if not times.is_unique:
    raise ValueError("time_index에 중복 시각이 있습니다 — 블록 정렬을 신뢰할 수 없습니다")

  shifted = times - pd.Timedelta(hours=1)
  starts = shifted.normalize() + pd.Timedelta(hours=1)
  positions = shifted.hour.to_numpy()

  # **`asi8`을 쓰지 않는다.** pandas 3의 datetime64 단위는 `us`인데 `pd.DatetimeIndex(정수)`는
  # `ns`로 읽는다 — 왕복시키면 시각이 조용히 1970년으로 접힌다. 정수는 정렬 키로만 쓰고
  # 시각 자체는 datetime64 배열로 들고 다닌다.
  ordinal = starts.to_numpy().astype("int64")
  order = np.lexsort((positions, ordinal))
  uniqueStarts, blockOf = np.unique(starts.to_numpy()[order], return_inverse=True)
  counts = np.bincount(blockOf, minlength=uniqueStarts.size)
  complete = counts == BLOCK_HOURS

  if require_complete and not bool(complete.all()):
    broken = pd.DatetimeIndex(uniqueStarts[~complete])
    raise RuntimeError(
      f"불완전 블록 {int((~complete).sum())}개가 남아 있습니다 (예: {list(broken[:3])}) — "
      "예측 경계를 block_bounds()로 넓히지 않았습니다 (설계서 13 3.3절)"
    )

  keep = complete[blockOf]
  keptOrder = order[keep]
  keptPositions = positions[keptOrder]
  expected = np.tile(np.arange(BLOCK_HOURS), int(complete.sum()))
  if keptPositions.size != expected.size or not np.array_equal(keptPositions, expected):
    raise RuntimeError("블록 내 시각 순서가 0~23이 아닙니다 — 블록 정렬이 깨졌습니다")

  return BlockLayout(
    block_starts=pd.DatetimeIndex(uniqueStarts[complete]),
    row_index=rowIndex[keptOrder],
    dropped_starts=pd.DatetimeIndex(uniqueStarts[~complete]),
    dropped_rows=int((~keep).sum()),
  )


def describe_blocks(layout):
  """블록 정렬 게이트(②)가 표로 보여 줄 값. 시작 01시 · 끝 00시 · span 23시간."""
  starts = layout.block_starts
  ends = starts + pd.Timedelta(hours=BLOCK_HOURS - 1)
  return {
    "블록": layout.blocks,
    "행": layout.rows,
    "시작 01시": bool((starts.hour == 1).all()),
    "끝 00시": bool((ends.hour == 0).all()),
    "span 23시간": bool(((ends - starts) == pd.Timedelta(hours=BLOCK_HOURS - 1)).all()),
    "버린 블록": int(len(layout.dropped_starts)),
    "버린 행": layout.dropped_rows,
  }


def stack_blocks(frame, layout, *, dtype=np.float32):
  """`(행, 컬럼)` 프레임 → `(블록, 24, 컬럼)` 텐서. 행은 layout의 순서로 고른다."""
  subset = frame.loc[layout.row_index]
  values = np.ascontiguousarray(subset.to_numpy(dtype=dtype))
  return values.reshape(layout.blocks, BLOCK_HOURS, values.shape[1])


def flatten_blocks(tensor, layout, columns):
  """`(블록, 24, C)` 텐서 → layout의 행 순서로 되돈 DataFrame."""
  values = np.asarray(tensor)
  if values.shape[:2] != (layout.blocks, BLOCK_HOURS):
    raise ValueError(f"텐서 모양 {values.shape}이 layout({layout.blocks}, {BLOCK_HOURS})과 다릅니다")
  flat = values.reshape(layout.blocks * BLOCK_HOURS, values.shape[2])
  if flat.shape[1] != len(columns):
    raise ValueError(f"컬럼 수가 다릅니다: {flat.shape[1]} vs {len(columns)}")
  return pd.DataFrame(flat, index=layout.row_index, columns=list(columns))


def all_nan_row_count(matrix):
  """전 컬럼이 NaN인 행 수. **조립 직후**(imputer 이전) 행렬에 건다.

  걸치는 블록을 넓히지 않고 `time_index`만 늘리면 left merge가 정확히 이런 행을 만들고
  imputer가 중앙값으로 채운다 — 예외 없이. 학습 구간 원본 NaN이 0건이므로 그런 행은
  전부 사고다 (설계서 13 3.3절).
  """
  values = np.asarray(matrix.to_numpy(dtype=float) if hasattr(matrix, "to_numpy") else matrix)
  if values.ndim != 2:
    raise ValueError("matrix는 2차원이어야 합니다")
  return int(np.isnan(values).all(axis=1).sum())


def missing_forecast_hours(time_index, frames, column="forecast_kst_dtm"):
  """예보 프레임이 덮지 못하는 시각. 전 컬럼 NaN 행을 **원인 쪽에서** 잡는다.

  `_align_to_time_axis()`는 예보 시각으로 left merge하므로, 어떤 시각이 두 예보 프레임에
  모두 있으면 전 컬럼 NaN 행은 생길 수 없다(calendar는 시간축 자체에서 만든다).
  imputer를 이미 지난 설계 행렬에서는 NaN을 셀 수 없으므로 이 검사를 대신 쓴다.
  """
  wanted = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(time_index))))
  missing = {}
  for name, frame in frames.items():
    available = pd.DatetimeIndex(pd.to_datetime(frame[column])).unique()
    gap = wanted.difference(available)
    if len(gap) > 0:
      missing[name] = gap
  return missing


# --------------------------------------------------------------------------------------
# 손실 — 계단을 직접 겨냥한다 (설계서 13 2절)
# --------------------------------------------------------------------------------------


def soft_price(error, tau=SOFT_TAU):
  """`π_τ(e) = 3·σ((0.08 − e)/τ) + 1·σ((0.06 − e)/τ)`.

  `π(e) = 3·1[e ≤ 0.08] + 1·1[e ≤ 0.06]`이 공식 계단과 **정확히** 같은 분해이고
  (검산: `e ≤ 0.06` → `3+1=4` · `0.06 < e ≤ 0.08` → `3+0=3` · `e > 0.08` → `0`),
  각 지시함수를 로지스틱으로 바꾼 것이 이 함수다. `τ → 0`이면 `π_τ → π`다.
  """
  outer, inner = FICR_TIER_EDGES[1], FICR_TIER_EDGES[0]
  high, low = FICR_TIER_PRICES[1], FICR_TIER_PRICES[0] - FICR_TIER_PRICES[1]
  return high * torch.sigmoid((outer - error) / tau) + low * torch.sigmoid((inner - error) / tau)


@dataclass(frozen=True)
class ScoredIndex:
  """창의 채점행 색인 — 그룹마다 따로 들고 있는다.

  `FICR`은 **그룹 안에서 `y` 가중 비율**이라 pooled로 계산하면 다른 양이 된다. 그래서
  손실도 그룹별로 낸 뒤 평균한다. `G`는 **그 창의 학습 행에 채점행이 하나 이상 있는
  그룹의 수**이며 빈 그룹은 평균에서 제외한다 — `metrics.metric_over()`와
  `gbm.run_window_pooled()`의 `trained`와 같은 규약이다.

  **`W_2022`에서는 `G = 2`다** (Group 3 라벨이 그 창에 한 행도 없다). 이것을 적지 않으면
  `n_g = 0`·`Σy = 0`이 되어 첫 스텝부터 손실이 `NaN`이 된다 (설계서 13 2.2절).
  """

  rows: tuple
  columns: tuple

  @property
  def groups(self):
    return len(self.columns)


def scored_index(actual, *, columns=TARGET_COLS, ratio=EVALUATION_RATIO):
  """`(행, 그룹)` 라벨(capacity factor)에서 그룹별 채점행 위치를 뽑는다."""
  values = np.asarray(actual, dtype=float)
  if values.ndim != 2 or values.shape[1] != len(columns):
    raise ValueError(f"actual은 (행, {len(columns)}) 이어야 합니다 (받은 {values.shape})")
  rows, kept = [], []
  for position, column in enumerate(columns):
    column_values = values[:, position]
    keep = np.flatnonzero(np.isfinite(column_values) & (column_values >= ratio))
    if keep.size == 0:
      continue
    rows.append(torch.as_tensor(keep, dtype=torch.long))
    kept.append(column)
  if not rows:
    raise ValueError("채점행이 있는 그룹이 없습니다")
  return ScoredIndex(rows=tuple(rows), columns=tuple(kept))


def soft_total_loss(prediction, actual, index, *, tau=SOFT_TAU, include_ficr=True):
  """`L_total = 0.5·NMAE − 0.5·soft-FICR`. 그룹별로 낸 뒤 평균한다.

  `L_total = 0.5 − (total의 soft 판)`이므로 최소화가 총점 최대화와 문자 그대로 같다.
  `include_ficr=False`면 첫 항만 남고 그것이 진단 arm **D1의 손실**이다 — 두 arm이
  같은 함수의 두 갈래라는 것이 `N1 − D1` 대비를 깨끗하게 만든다 (설계서 13 3.5절).
  """
  nmaeParts, ficrParts = [], []
  for position, rows in enumerate(index.rows):
    predicted = prediction[rows, position]
    observed = actual[rows, position]
    error = (predicted - observed).abs()
    nmaeParts.append(error.mean())
    if include_ficr:
      price = soft_price(error, tau)
      ficrParts.append((observed * price).sum() / (FICR_TIER_PRICES[0] * observed.sum()))
  loss = 0.5 * torch.stack(nmaeParts).mean()
  if include_ficr:
    loss = loss - 0.5 * torch.stack(ficrParts).mean()
  return loss


def pinball_loss(quantiles, actual, mask, alphas):
  """분위 회귀 손실. **전 행에서 낸다** (설계서 13 결정 로그 13).

  채점행에서만 내면 분위 곡선이 `y ≥ 0.10`에 조건부가 되고, 그 위에서
  `decision.decide()`가 다시 `lower = EVALUATION_RATIO`로 적분 하한을 걸어 **같은 절단을
  두 번** 세게 된다 — 설계서 12 결정 로그 8이 금지한 오류다. M12의 C2도 전 행으로
  학습했으므로 이 처리가 "C2와 직접 대응"을 성립시킨다.
  """
  difference = actual.unsqueeze(-1) - quantiles
  levels = alphas.view(1, 1, -1)
  penalty = torch.maximum(levels * difference, (levels - 1.0) * difference)
  return penalty[mask].mean()


def hard_scores(prediction, actual, index):
  """`metrics.py`의 **계단**으로 낸 `(total, 1-NMAE, FICR)`. 보고·판정 전용이다.

  soft-`π`는 손실에만 쓰고 여기 오지 않는다 — 두 경로가 섞이면 설계서 12 10.10절의
  단위 버그와 같은 종류가 된다.
  """
  predicted = np.asarray(prediction, dtype=float)
  observed = np.asarray(actual, dtype=float)
  nmaeParts, ficrParts = [], []
  for position, rows in enumerate(index.rows):
    picked = rows.numpy()
    error = np.abs(predicted[picked, position] - observed[picked, position])
    truth = observed[picked, position]
    nmaeParts.append(float(error.mean()))
    price = np.select(
      [error <= FICR_TIER_EDGES[0], error <= FICR_TIER_EDGES[1]],
      [FICR_TIER_PRICES[0], FICR_TIER_PRICES[1]],
      default=0.0,
    )
    ficrParts.append(float((truth * price).sum() / (FICR_TIER_PRICES[0] * truth.sum())))
  oneMinusNmae = 1.0 - float(np.mean(nmaeParts))
  ficr = float(np.mean(ficrParts))
  return 0.5 * oneMinusNmae + 0.5 * ficr, oneMinusNmae, ficr


# --------------------------------------------------------------------------------------
# 망 (설계서 13 3.2절)
# --------------------------------------------------------------------------------------


class SequenceNet(nn.Module):
  """공유 몸통 + 주 헤드 (+ arm 고유 보조 헤드).

  ```
  입력   (블록, 24, F)
  공유   Linear(F → 128) → ReLU → Dropout(0.1)
         → 2층 양방향 LSTM(hidden=128, dropout=0.1)      출력 (블록, 24, 256)
  주헤드 Linear(256 → main_outputs)
  ```

  **그룹은 행 복제가 아니라 출력 채널이다.** `all_group` scope에서는 세 타깃이 같은 550
  superset을 쓰므로 한 번의 forward로 세 그룹을 낸다. pooled의 성질(표현을 세 그룹이
  공유하고 **학습 라벨이 없는 그룹도 예측이 나온다**)은 공유 몸통이 그대로 유지한다 —
  `W_2022`에서 G3 채널은 기울기를 한 번도 받지 않지만 예측은 나온다.

  **모듈 생성 순서가 계약이다** — 공유 몸통 → 주 헤드 → 보조 헤드. 순서를 바꾸면 난수
  소비가 밀려 공유 파라미터의 초기값이 arm마다 갈린다.
  """

  def __init__(self, n_features, *, main_outputs, aux_outputs=0, params=None):
    super().__init__()
    settings = dict(SEQUENCE_PARAMS if params is None else params)
    self.n_features = int(n_features)
    self.main_outputs = int(main_outputs)
    self.aux_outputs = int(aux_outputs)
    self.params = settings

    hidden = int(settings["hidden"])
    projection = int(settings["projection"])
    dropout = float(settings["dropout"])

    # ① 공유 몸통 — 네 arm이 비트 동일하게 초기화돼야 하는 부분이다.
    self.projection = nn.Linear(self.n_features, projection)
    self.lstm = nn.LSTM(
      projection,
      hidden,
      num_layers=int(settings["layers"]),
      batch_first=True,
      bidirectional=True,
      dropout=dropout,
    )
    # ② 주 헤드 — arm의 주 출력. N1·N2·D1은 3채널, D2는 30채널(3그룹 × 분위 10)이다.
    self.head = nn.Linear(2 * hidden, self.main_outputs)
    # ③ arm 고유 헤드 — N2의 SCADA 보조 헤드만 여기 온다.
    self.aux_head = nn.Linear(2 * hidden, self.aux_outputs) if self.aux_outputs else None

    # 파라미터가 없어 난수를 소비하지 않는다. 순서 계약에 영향이 없으므로 뒤에 만든다.
    self.activation = nn.ReLU()
    self.dropout = nn.Dropout(dropout)

  def forward(self, features):
    hidden = self.dropout(self.activation(self.projection(features)))
    hidden, _ = self.lstm(hidden)
    main = self.head(hidden)
    aux = None if self.aux_head is None else self.aux_head(hidden)
    return main, aux


def build_arm_model(arm, n_features, *, params=None, seed=SEQUENCE_SEED):
  """arm 하나의 망을 사전 등록된 순서로 만든다. `manual_seed`를 **여기서** 건다."""
  spec = ARM_SPECS[arm]
  torch.manual_seed(int(seed))
  return SequenceNet(
    n_features,
    main_outputs=spec.main_outputs,
    aux_outputs=spec.aux_outputs,
    params=params,
  )


def count_parameters(model):
  return int(sum(parameter.numel() for parameter in model.parameters()))


def shared_state_hash(model):
  """공유 몸통 파라미터의 sha256. 게이트 ⑤가 네 arm에서 이 값이 같은지 본다."""
  digest = hashlib.sha256()
  state = model.state_dict()
  for name in sorted(state):
    if name.split(".")[0] in SHARED_MODULE_NAMES:
      digest.update(name.encode("utf-8"))
      digest.update(np.ascontiguousarray(state[name].detach().cpu().numpy()).tobytes())
  return digest.hexdigest()


# --------------------------------------------------------------------------------------
# 학습 (설계서 13 3.2·4.3·4.4절)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SequenceRun:
  """arm 하나 · 창 하나의 학습 결과."""

  arm: str
  window: str
  predictions: np.ndarray
  history: pd.DataFrame
  parameter_count: int
  shared_hash: str
  groups: int
  train_blocks: int
  seconds: float
  model: object = field(default=None, repr=False)


def _contribution_ratio(aux_term, objective):
  """`λ·L_aux / |L_total|` — 설계서 13 표⑩·예상 8이 쓰는 기여 비.

  **분모에 절댓값을 씌우는 것이 구현상의 읽기다.** 설계서는 `λ·L_aux / L_total`이라고
  적었는데 `L_total = 0.5 − total`이라 실제 운영 수준(`total ≈ 0.63`)에서는 **음수**이고
  학습 도중 0을 지난다. 부호가 붙은 그대로면 "10% 미만" 판정이 성립하지 않으므로
  크기끼리 견준다. 판정 기준(10%)은 설계서 그대로이며 바꾸지 않는다.
  """
  if not np.isfinite(aux_term):
    return float("nan")
  scale = abs(float(objective))
  if scale < 1e-12:
    return float("nan")
  return float(aux_term) / scale


def _contribution_share(aux_term, objective):
  """`λ·L_aux / (|L_total| + λ·L_aux)` — 0을 지나도 무너지지 않는 지분 형태.

  기여 비의 분모가 0 근처를 지나는 구간에서 곡선이 발산하므로 보조로 함께 남긴다.
  판정은 사전 등록된 기여 비로 하고 이 열은 그림에만 쓴다.
  """
  if not np.isfinite(aux_term):
    return float("nan")
  denominator = abs(float(objective)) + float(aux_term)
  if denominator <= 0.0:
    return float("nan")
  return float(aux_term) / denominator


def standardise(train_tensor, *tensors):
  """창의 학습 텐서로 평균·표준편차를 내고 전부에 같은 변환을 건다.

  검증 구간 값으로 fit하는 것은 설계서 06 2.2·5.5절의 절대 금지다. 표준화 통계를
  이 함수 밖에서 만들 수 있게 열어 두지 않는 이유가 그것이다.
  """
  values = np.asarray(train_tensor, dtype=np.float32)
  mean = values.reshape(-1, values.shape[-1]).mean(axis=0)
  deviation = values.reshape(-1, values.shape[-1]).std(axis=0)
  # 상수 컬럼은 표준편차가 0이다 — imputer가 채운 빈 피처가 여기 온다. 1로 두면 값이
  # 0으로 남고, 0으로 나누면 전 망이 NaN이 된다.
  scale = np.where(deviation > 0.0, deviation, 1.0).astype(np.float32)
  applied = [((values - mean) / scale).astype(np.float32)]
  for tensor in tensors:
    applied.append(((np.asarray(tensor, dtype=np.float32) - mean) / scale).astype(np.float32))
  return tuple(applied)


def train_arm(
  arm,
  *,
  window,
  train_features,
  train_labels,
  predict_features,
  scada=None,
  alphas=None,
  params=None,
  tau=SOFT_TAU,
  aux_weight=AUX_WEIGHT,
  seed=SEQUENCE_SEED,
  epochs=None,
  eval_every=EVAL_EVERY,
  keep_model=True,
  progress=None,
):
  """창 하나에서 arm 하나를 학습하고 예측 텐서를 돌려준다.

  **full-batch를 쓰는 이유는 속도가 아니다.** `FICR`은 그룹 전체에 대한 비율이라
  (`Σ y·π / 4Σy`) 미니배치로 자르면 분모가 배치마다 달라져 **목적함수 자체가 공식 산식과
  달라진다.** full-batch면 손실이 그 창의 `total`의 soft 판과 문자 그대로 같다. 부수 효과
  둘 — 셔플 RNG가 사라져 재현이 쉬워지고, 창당 최대 38MB라 메모리도 문제가 없다
  (설계서 13 4.4절).

  표준화는 **창의 학습 텐서**에서만 fit한다. 예측 텐서에는 같은 변환을 걸기만 한다.

  > **`[0, 1]` clip은 최종 출력에만 걸고 손실 안에는 두지 않는다** (설계서 13 3.4절이
  > 요구하는 것도 "최종 출력"이다). 처음에는 반대로 두었다 —
  > `calibration.Calibration.__call__`이 fit과 적용을 같은 함수로 지나게 한 계약을
  > 그대로 옮기면 손실이 그 창의 `total`의 soft 판과 문자 그대로 같아지기 때문이다.
  > **그 이식이 틀렸고, 대역 dry run이 값으로 잡았다.**
  >
  > `clamp`는 구간 밖에서 기울기가 정확히 0이다. 출력 채널 하나가 **전 행에서** 구간
  > 밖으로 나가면 그 채널의 헤드 파라미터는 기울기를 한 방울도 못 받고 **영구히
  > 죽는다** — 40에폭 dry run에서 `W_2022_2023H1`의 N2가 Group 3 평균 이용률
  > `0.000000`으로 정확히 그렇게 됐다. 그 창은 G3 라벨이 18개월 중 6개월뿐이라
  > 초기에 음수로 내려가기 쉽고, 한 번 내려가면 돌아올 경로가 없다.
  >
  > `calibration`의 계약이 안전했던 이유는 그쪽이 **스칼라 `b` 하나의 격자 탐색**이라
  > 기울기가 아예 없기 때문이다. 경사하강법에 같은 계약을 옮기면 죽은 채널이 생긴다.
  > 손실을 원 출력에서 내면 L1 항의 기울기가 언제나 `y ∈ [0, 1]` 쪽을 가리키므로
  > 예측은 스스로 구간 안으로 들어오고, 구간 안에서는 두 목적함수가 같다.
  """
  spec = ARM_SPECS[arm]
  settings = dict(SEQUENCE_PARAMS if params is None else params)
  totalEpochs = int(settings["epochs"] if epochs is None else epochs)
  started = time.perf_counter()

  trainStandard, predictStandard = standardise(train_features, predict_features)
  features = torch.from_numpy(trainStandard)
  predictTensor = torch.from_numpy(predictStandard)

  labels = np.asarray(train_labels, dtype=np.float32)
  flatLabels = labels.reshape(-1, labels.shape[-1])
  index = scored_index(flatLabels)
  actual = torch.from_numpy(np.nan_to_num(flatLabels, nan=0.0))
  finite = torch.from_numpy(np.isfinite(flatLabels))

  levels = None
  if spec.loss == "pinball":
    if alphas is None:
      raise ValueError("D2는 분위 격자(alphas)가 필요합니다")
    levels = torch.as_tensor(np.asarray(alphas, dtype=np.float32))
    if spec.main_outputs != len(TARGET_COLS) * levels.numel():
      raise ValueError(
        f"{arm}의 주 헤드 채널 {spec.main_outputs}이 3그룹 × 분위 {levels.numel()}와 다릅니다"
      )

  auxTarget = auxMask = None
  if spec.aux_outputs:
    if scada is None:
      raise ValueError(f"{arm}은 SCADA 보조 타깃이 필요합니다")
    auxValues = np.asarray(scada, dtype=np.float32).reshape(-1, SCADA_CHANNELS)
    auxTarget = torch.from_numpy(np.nan_to_num(auxValues, nan=0.0))
    auxMask = torch.from_numpy(np.isfinite(auxValues))
    if not bool(auxMask.any()):
      raise ValueError(f"{arm}의 SCADA 유효 셀이 없습니다")

  model = build_arm_model(arm, features.shape[-1], params=settings, seed=seed)
  sharedHash = shared_state_hash(model)
  parameterCount = count_parameters(model)

  optimiser = torch.optim.AdamW(
    model.parameters(),
    lr=float(settings["learning_rate"]),
    weight_decay=float(settings["weight_decay"]),
  )
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimiser, T_max=totalEpochs, eta_min=0.0
  )

  rows = []
  model.train()
  for epoch in range(1, totalEpochs + 1):
    optimiser.zero_grad(set_to_none=True)
    main, aux = model(features)
    flatMain = main.reshape(-1, main.shape[-1])

    if spec.loss == "pinball":
      curves = flatMain.reshape(-1, len(TARGET_COLS), levels.numel())
      objective = pinball_loss(curves, actual, finite, levels)
      mainTerm = float(objective.detach())
      ficrTerm = float("nan")
    else:
      # **clip하지 않는다.** 아래 docstring 참조 — `clamp`를 손실 안에 두면 구간 밖으로
      # 나간 출력 채널이 기울기를 한 방울도 못 받아 영구히 죽는다.
      objective = soft_total_loss(
        flatMain, actual, index, tau=tau, include_ficr=spec.loss == "soft_total"
      )
      with torch.no_grad():
        mainTerm = float(soft_total_loss(flatMain, actual, index, tau=tau, include_ficr=False))
      ficrTerm = float(objective.detach()) - mainTerm

    auxTerm = float("nan")
    loss = objective
    if spec.aux_outputs:
      flatAux = aux.reshape(-1, aux.shape[-1])
      auxLoss = ((flatAux - auxTarget).abs())[auxMask].mean()
      auxTerm = float(aux_weight) * float(auxLoss.detach())
      loss = loss + float(aux_weight) * auxLoss

    if epoch == 1 and not bool(torch.isfinite(loss)):
      raise RuntimeError(f"{arm}/{window}: 첫 스텝의 손실이 유한하지 않습니다 (게이트 ⑥)")

    loss.backward()
    optimiser.step()
    scheduler.step()

    objectiveValue = float(objective.detach())
    record = {
      "epoch": epoch,
      "loss": float(loss.detach()),
      "L_total": objectiveValue,
      "0.5·NMAE": mainTerm,
      "−0.5·soft-FICR": ficrTerm,
      "λ·L_aux": auxTerm,
      "기여 비": _contribution_ratio(auxTerm, objectiveValue),
      "기여 지분": _contribution_share(auxTerm, objectiveValue),
      "lr": float(scheduler.get_last_lr()[0]),
      "total(계단)": float("nan"),
    }
    if spec.loss != "pinball" and (epoch % int(eval_every) == 0 or epoch in (1, totalEpochs)):
      model.eval()
      with torch.no_grad():
        evaluated, _ = model(features)
      model.train()
      flatEvaluated = evaluated.reshape(-1, evaluated.shape[-1]).clamp(0.0, 1.0).numpy()
      record["total(계단)"] = hard_scores(flatEvaluated, flatLabels, index)[0]
    rows.append(record)
    if progress is not None:
      progress(arm, window, epoch, record)

  model.eval()
  with torch.no_grad():
    predicted, _ = model(predictTensor)
  if spec.loss != "pinball":
    predicted = predicted.clamp(0.0, 1.0)

  return SequenceRun(
    arm=arm,
    window=window,
    predictions=predicted.numpy(),
    history=pd.DataFrame(rows).set_index("epoch"),
    parameter_count=parameterCount,
    shared_hash=sharedHash,
    groups=index.groups,
    train_blocks=int(features.shape[0]),
    seconds=time.perf_counter() - started,
    model=model if keep_model else None,
  )


# --------------------------------------------------------------------------------------
# 게이트 여섯 (설계서 13 4.5절) — 하나라도 어긋나면 RuntimeError로 멈춘다
# --------------------------------------------------------------------------------------


def assert_runtime(*, threads=TORCH_THREADS, version=TORCH_VERSION):
  """스레드 수와 torch 버전. 재현 게이트의 실질적 내용이다 (설계서 13 5.6절).

  스레드 16 vs 22가 실측으로 `3.199e-4`를 낸다 — 요구선 `0.0001741`의 `1.84`배다.
  머신·스레드 수·torch 버전·BLAS 스레딩 설정 중 하나라도 바뀌면 M13의 값은 재현되지
  않는다.
  """
  actualThreads = int(torch.get_num_threads())
  actualVersion = str(torch.__version__)
  if actualThreads != int(threads):
    raise RuntimeError(
      f"torch 스레드가 {actualThreads}입니다 — 사전 등록 {threads}와 다릅니다. "
      f"torch.set_num_threads({threads})를 먼저 부르세요 (설계서 13 5.6절)"
    )
  if actualVersion != str(version):
    raise RuntimeError(
      f"torch가 {actualVersion}입니다 — 사전 등록 {version}과 다릅니다. "
      f"pip install torch=={str(version).split('+')[0]} 로 맞춘 뒤 커널을 재시작하세요"
    )
  return {"threads": actualThreads, "torch": actualVersion}


def assert_utilisation(frame, *, columns=None, capacity=None, label="", bounds=UTILISATION_RANGE):
  """게이트 ① 단위 — arm별 평균 이용률이 `0.05`~`0.95` 밖이면 중단한다.

  M12 첫 실행에서 이미 정규화인 예측을 설비용량으로 한 번 더 나눠 1e-5 규모로 붕괴했고
  그때 규칙이 조용히 아무 일도 하지 않았다. 값으로 막는다 (설계서 12 10.10절).

  `columns`를 주면 그 그룹만 본다. **학습 라벨이 없는 그룹의 출력 채널은 검사 대상이
  아니다.** 그룹이 행 복제가 아니라 출력 채널인 구조에서는 그 채널이 기울기를 한 번도
  받지 못하므로 예측이 의미를 갖지 않으며, 동시에 어느 fold에서도 채점되지 않는다
  (`folds.scoreable_targets()`가 학습 라벨이 있는 그룹만 남긴다). `W_2022`의 Group 3이
  정확히 그 자리이고, 대역 dry run에서 평균 이용률 `0.000000`으로 드러났다.
  """
  capacities = CAPACITY_KWH if capacity is None else capacity
  wanted = (
    list(frame.columns)
    if columns is None
    else [column for column in columns if column in frame.columns]
  )
  if not wanted:
    raise RuntimeError(f"게이트 ① 단위 실패 {label}: 검사할 그룹이 하나도 없습니다")
  rows = []
  for column in wanted:
    values = frame[column].to_numpy(dtype=float)
    rows.append({
      "그룹": column,
      "평균 이용률": float(np.nanmean(values) / capacities[column]),
    })
  table = pd.DataFrame(rows)
  bad = table[(table["평균 이용률"] < bounds[0]) | (table["평균 이용률"] > bounds[1])]
  if len(bad) > 0:
    raise RuntimeError(
      f"게이트 ① 단위 실패 {label}: 평균 이용률이 {bounds} 밖입니다\n{bad.to_string(index=False)}"
    )
  return table


def assert_block_assembly(layout, *, time_index=None, weather_frames=None, matrix=None, label=""):
  """게이트 ② 블록 정렬·조립.

  세 가지를 함께 본다.

  1. 모든 블록이 시작 01시 · 끝 00시 · span 23시간 · 24행 (`describe_blocks()`).
  2. 예측 시각을 두 예보 프레임이 **전부** 덮는다 — 덮으면 left merge가 전 컬럼 NaN 행을
     만들 수 없다. imputer를 이미 지난 설계 행렬에서는 NaN을 셀 수 없으므로 원인 쪽에서
     잡는다 (`missing_forecast_hours()`).
  3. 조립 직후 행렬을 넘기면 전 컬럼 NaN 행을 직접 센다 (`all_nan_row_count()`).
  """
  summary = describe_blocks(layout)
  if not (summary["시작 01시"] and summary["끝 00시"] and summary["span 23시간"]):
    raise RuntimeError(f"게이트 ② 블록 정렬 실패 {label}: {summary}")
  if layout.dropped_rows:
    summary["경고"] = f"불완전 블록 {summary['버린 블록']}개를 버렸다"

  if weather_frames is not None:
    if time_index is None:
      raise ValueError("weather_frames를 검사하려면 time_index가 필요합니다")
    gaps = missing_forecast_hours(time_index, weather_frames)
    if gaps:
      detail = {name: len(hours) for name, hours in gaps.items()}
      raise RuntimeError(
        f"게이트 ② 조립 실패 {label}: 예보가 덮지 못하는 시각 {detail} — "
        "전 컬럼 NaN 행이 만들어집니다 (설계서 13 3.3절)"
      )
    summary["예보 결손 시각"] = 0

  if matrix is not None:
    count = all_nan_row_count(matrix)
    if count:
      raise RuntimeError(f"게이트 ② 조립 실패 {label}: 전 컬럼 NaN 행 {count}개")
    summary["전 컬럼 NaN 행"] = 0
  return summary


def assert_scada_scale(ratios, *, bounds=SCADA_RATIO_RANGE, registered=None):
  """게이트 ③ SCADA 스케일 — 그룹-시간 집계 합계비가 `0.95`~`1.05` 밖이면 중단한다."""
  expected = SCADA_REGISTERED_RATIO if registered is None else registered
  rows = []
  for column, value in ratios.items():
    rows.append({
      "그룹": column,
      "합계비": float(value),
      "사전 등록": expected.get(column, float("nan")),
      "차": float(value) - expected.get(column, float("nan")),
    })
  table = pd.DataFrame(rows).set_index("그룹")
  bad = table[(table["합계비"] < bounds[0]) | (table["합계비"] > bounds[1])]
  if len(bad) > 0:
    raise RuntimeError(f"게이트 ③ SCADA 스케일 실패: 합계비가 {bounds} 밖입니다\n{bad}")
  return table


def assert_no_scada_features(feature_columns, *, prefixes=("vestas_", "unison_")):
  """게이트 ④㉮ — 입력 피처 컬럼에 SCADA 접두사가 하나도 없어야 한다.

  `data_description.md:261`이 평가 기간 SCADA 사용을 금지하고, 보조 타깃 경로가
  성립하는 근거는 오직 "추론에 SCADA가 필요 없다" 하나다.
  """
  leaked = [
    column for column in feature_columns if any(str(column).startswith(p) for p in prefixes)
  ]
  if leaked:
    raise RuntimeError(f"게이트 ④㉮ 실패: 입력 피처에 SCADA 컬럼이 있습니다 — {leaked[:8]}")
  return len(leaked)


def assert_aux_head_isolated(model, features):
  """게이트 ④㉯ — 보조 헤드를 제거한 사본과 주 헤드 출력이 **비트 동일**해야 한다.

  검사를 "그래프에 SCADA가 없는가"로 두면 항상 참이라 공허하다. 두 헤드가 공유 몸통에서
  병렬로 갈라지므로 이것은 참이어야 하고, 참이 아니면 배관이 잘못된 것이다.
  """
  if model.aux_head is None:
    raise ValueError("보조 헤드가 없는 모델에는 걸 수 없는 검사입니다")
  stripped = SequenceNet(
    model.n_features, main_outputs=model.main_outputs, aux_outputs=0, params=model.params
  )
  stripped.load_state_dict(
    {name: value for name, value in model.state_dict().items() if not name.startswith("aux_head.")}
  )
  wasTraining = model.training
  model.eval()
  stripped.eval()
  with torch.no_grad():
    full, _ = model(features)
    bare, _ = stripped(features)
  if wasTraining:
    model.train()
  if not torch.equal(full, bare):
    worst = float((full - bare).abs().max())
    raise RuntimeError(
      f"게이트 ④㉯ 실패: 보조 헤드를 떼면 주 헤드 출력이 달라집니다 (최대 절대차 {worst:.3e})"
    )
  return True


def assert_shared_initialisation(models, *, counts=None):
  """게이트 ⑤ 망 동일성 — 공유 파라미터 해시가 비트 동일 · 파라미터 수가 등록값과 같다."""
  expected = PARAMETER_COUNTS if counts is None else counts
  rows = []
  for arm, model in models.items():
    rows.append({
      "arm": arm,
      "파라미터": count_parameters(model),
      "등록값": expected.get(arm),
      "공유 해시": shared_state_hash(model),
    })
  table = pd.DataFrame(rows).set_index("arm")
  mismatched = table[table["파라미터"] != table["등록값"]]
  if len(mismatched) > 0:
    raise RuntimeError(f"게이트 ⑤ 실패: 파라미터 수가 등록값과 다릅니다\n{mismatched}")
  hashes = set(table["공유 해시"])
  if len(hashes) != 1:
    raise RuntimeError(
      f"게이트 ⑤ 실패: 공유 파라미터 초기값이 arm마다 다릅니다 ({len(hashes)}종) — "
      "모듈 생성 순서가 어긋났습니다 (설계서 13 3.2절)\n" + table.to_string()
    )
  return table


def assert_loss_health(run, *, expected_groups, label=""):
  """게이트 ⑥ 손실 건전성 — 손실 그룹 수 == 라벨이 있는 그룹 수 · 손실이 전부 유한하다."""
  if int(run.groups) != int(expected_groups):
    raise RuntimeError(
      f"게이트 ⑥ 실패 {label}: 손실 그룹이 {run.groups}개인데 라벨이 있는 그룹은 "
      f"{expected_groups}개입니다 (설계서 13 2.2절)"
    )
  values = run.history["loss"].to_numpy(dtype=float)
  if not np.isfinite(values).all():
    first = int(np.flatnonzero(~np.isfinite(values))[0]) + 1
    raise RuntimeError(f"게이트 ⑥ 실패 {label}: {first}에폭에서 손실이 유한하지 않습니다")
  return {"그룹": int(run.groups), "첫 손실": float(values[0]), "끝 손실": float(values[-1])}


__all__ = [
  "ARM_SPECS",
  "AUX_WEIGHT",
  "BLOCK_HOURS",
  "EPSILON_REPRO_LIMIT",
  "EVAL_EVERY",
  "PARAMETER_COUNTS",
  "SCADA_CHANNELS",
  "SCADA_GROUP_OF",
  "SCADA_RATED_KWH",
  "SCADA_REGISTERED_RATIO",
  "SCADA_SPIKE_LIMIT",
  "SCADA_TURBINES",
  "SEQUENCE_PARAMS",
  "SEQUENCE_SEED",
  "SHARED_MODULE_NAMES",
  "SOFT_TAU",
  "TORCH_THREADS",
  "TORCH_VERSION",
  "TRAINED_ARMS",
  "ArmSpec",
  "BlockLayout",
  "ScoredIndex",
  "SequenceNet",
  "SequenceRun",
  "all_nan_row_count",
  "assert_aux_head_isolated",
  "assert_block_assembly",
  "assert_loss_health",
  "assert_no_scada_features",
  "assert_runtime",
  "assert_scada_scale",
  "assert_shared_initialisation",
  "assert_utilisation",
  "block_bounds",
  "block_start_of",
  "build_arm_model",
  "build_block_layout",
  "count_parameters",
  "describe_blocks",
  "flatten_blocks",
  "hard_scores",
  "load_scada_hourly",
  "missing_forecast_hours",
  "pinball_loss",
  "scada_group_energy",
  "scada_scale_ratios",
  "scored_index",
  "shared_state_hash",
  "soft_price",
  "soft_total_loss",
  "stack_blocks",
  "standardise",
  "train_arm",
]
