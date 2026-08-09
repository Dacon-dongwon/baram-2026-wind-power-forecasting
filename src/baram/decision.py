"""조건부 결정규칙 — 행마다 기대 정산 이득을 최대화하는 점 (설계서 12 M12).

**왜 별도 모듈인가.** `calibration.py`의 `Calibration`은 정규화 예측 하나만 받는
`p̂ → p` 함수다. 그 형태로는 설계서 11이 지목한 것을 표현할 수 없다 — M11은
"여지는 칸이 아니라 행에 있다"로 끝났고(설계서 11 10.5절), 회수하려면 밀기 폭이
**같은 `p̂`에서도 행마다** 달라야 하기 때문이다. 여기 규칙은 행의 조건부 분포를
받아 점을 고르므로 `Calibration`의 서명에 들어가지 않는다.

**세 가지를 코드로 못 박는다.**

1. 목적함수는 **공식 산식의 행 기여 그대로**다 (설계서 12 2.1절).

       u(p) = y·π(|p − y|) / (4·μ_g) − |p − y|

   `π`는 `metrics.py`의 계단이고 `μ_g`는 채점행 `y`의 그룹 평균이다. FICR 단독이나
   가중 변형을 쓰지 않는다 — 노트북 16 Decision Box ㉘와 같은 이유다.

2. 채점 필터(`y ≥ EVALUATION_RATIO`)는 **기대값의 적분 하한**으로 들어간다.
   채점되지 않는 실현은 두 항 모두에 0을 기여하므로 이것이 산식과 문자 그대로 같다.
   잘린 분포를 다시 정규화하지 **않는다** — 행마다의 argmax를 바꾸지 않고, 하지 않는
   쪽이 "채점되지 않으면 기여가 0"과 같다.

3. 조건부 분포는 **분위 곡선 하나로 통일**하고 구간별 균등 밀도로 복원한다
   (설계서 12 3.1절). 원자 근사를 쓰면 `±0.06` 창의 경계가 원자 위치에 걸려 argmax가
   이산적으로 튄다. 구간별 균등이면 `F`와 부분 1차 적률이 닫힌 형태이고 계단의
   기대값이 **정확히** 적분된다.

**규칙에는 fit되는 파라미터가 없다.** 격자 위의 argmax는 계산이지 적합이 아니다.
이것이 `binned_metric`(구간마다 `total`을 직접 최대화하는 좌표 상승)과의 차이이며,
설계서 12 1.1절이 이 사이클을 여는 근거로 삼은 지점이다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from baram.calibration import BIAS_GRID
from baram.calibration import FICR_TIER_EDGES
from baram.calibration import FICR_TIER_PRICES
from baram.calibration import price_band
from baram.folds import label_mask
from baram.folds import weather_slice
from baram.gbm import GROUP_ID_COLUMN
from baram.gbm import GROUP_ID_VALUES
from baram.gbm import _shared_feature_columns
from baram.gbm import _stack_group_rows
from baram.metrics import CAPACITY_KWH
from baram.metrics import EVALUATION_RATIO
from baram.metrics import TARGET_COLS


# 사전 등록된 분위 격자 (설계서 12 3.1절). 간격이 균등하고 양 끝 꼬리 질량이 각각
# `0.05`라 구간별 질량이 `0.05 / 0.10 × 9 / 0.05`로 정확히 1이 된다.
ALPHAS = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)

# 잔차 규모 모델 예측의 하한 (설계서 12 3.2절). 0이나 음수 폭은 분포를 퇴화시킨다.
SPREAD_FLOOR = 0.005

# 결정점 탐색 격자. **`calibration.BIAS_GRID`와 같은 것을 쓴다** — 설계서 07 9절이
# 고정한 `narrow` 범위이고, 여기서 다른 격자를 정의하면 두 값이 갈릴 수 있다.
DECISION_GRID = BIAS_GRID

# 행 묶음 크기. `(chunk, grid, segments)` 임시 배열의 크기를 정한다.
DEFAULT_CHUNK = 2048


# --------------------------------------------------------------------------------------
# 조건부 분포 — 분위 곡선의 구간별 균등 복원
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RowDistribution:
  """행별 구간별 균등 밀도. `edges`가 `(행, 구간+1)`, `masses`가 `(행, 구간)`이다.

  구간 폭이 0인 조각은 그 자리의 **원자**로 다룬다 — 분위가 겹치거나 지지집합이
  `[0, 1]` 밖으로 나가 잘릴 때 정상적으로 생긴다.
  """

  edges: np.ndarray
  masses: np.ndarray

  def __post_init__(self):
    if self.edges.ndim != 2 or self.masses.ndim != 2:
      raise ValueError("edges와 masses는 2차원이어야 합니다")
    if self.edges.shape[0] != self.masses.shape[0]:
      raise ValueError("edges와 masses의 행 수가 다릅니다")
    if self.edges.shape[1] != self.masses.shape[1] + 1:
      raise ValueError("edges는 masses보다 열이 하나 많아야 합니다")

  @property
  def rows(self):
    return int(self.edges.shape[0])


def monotone_quantiles(quantiles):
  """행마다 누적 최대로 단조화한다 (설계서 12 3.3절).

  분위 회귀는 `α`마다 따로 학습하므로 예측이 교차할 수 있다. 사후에 고르는 처리가
  아니라 사전 등록된 고정 처리다.
  """
  values = np.asarray(quantiles, dtype=float)
  if values.ndim != 2:
    raise ValueError("quantiles는 (행, 분위) 2차원이어야 합니다")
  return np.maximum.accumulate(values, axis=1)


def quantile_curve_distribution(quantiles, alphas=ALPHAS, *, support=(0.0, 1.0)):
  """분위 곡선 `(행, len(alphas))` → 구간별 균등 `RowDistribution`.

  이웃한 두 분위 사이에 `α` 간격만큼의 질량을 고르게 깔고, 양쪽 꼬리에는 각각
  `alphas[0]`과 `1 - alphas[-1]`을 **인접 구간과 같은 폭**으로 깐다. 질량 합은 1이다.

  `support`로 지지집합을 자른다. 라벨이 capacity factor라 `y ∈ [0, 1]`은 정의이고
  선택이 아니다 — 잘린 조각은 경계 위의 원자가 되며 질량은 보존된다.
  """
  values = np.asarray(quantiles, dtype=float)
  levels = np.asarray(alphas, dtype=float)
  if values.ndim != 2 or values.shape[1] != levels.size:
    raise ValueError(f"quantiles는 (행, {levels.size}) 이어야 합니다 (받은 {values.shape})")
  if levels.size < 2:
    raise ValueError("alphas는 둘 이상이어야 합니다")
  if not np.all(np.diff(levels) > 0):
    raise ValueError("alphas는 증가해야 합니다")
  if not (0.0 < levels[0] and levels[-1] < 1.0):
    raise ValueError("alphas는 (0, 1) 열린 구간이어야 합니다")

  lowWidth = values[:, 1] - values[:, 0]
  highWidth = values[:, -1] - values[:, -2]
  edges = np.concatenate(
    [(values[:, 0] - lowWidth)[:, None], values, (values[:, -1] + highWidth)[:, None]],
    axis=1,
  )
  edges = np.maximum.accumulate(np.clip(edges, support[0], support[1]), axis=1)

  interior = np.diff(levels)
  masses = np.concatenate(
    [
      np.full((values.shape[0], 1), float(levels[0])),
      np.broadcast_to(interior, (values.shape[0], interior.size)),
      np.full((values.shape[0], 1), float(1.0 - levels[-1])),
    ],
    axis=1,
  )
  return RowDistribution(edges=edges, masses=np.ascontiguousarray(masses))


def location_scale_distribution(location, scale, standard_quantiles, alphas=ALPHAS, **kwargs):
  """`q(α) = location + scale · Z(α)` (설계서 12 3.2절 — 후보 C1).

  `standard_quantiles`는 표준화 잔차 `z = (y − p̂) / ŝ`의 분위 `Z(α)`이며 창마다
  하나씩 있다. 위치는 운영 예측이 그대로 맡고 폭만 행마다 달라진다.
  """
  loc = np.asarray(location, dtype=float)
  sc = np.asarray(scale, dtype=float)
  z = np.asarray(standard_quantiles, dtype=float)
  if loc.shape != sc.shape or loc.ndim != 1:
    raise ValueError("location과 scale은 같은 길이의 1차원이어야 합니다")
  if z.ndim != 1 or z.size != len(alphas):
    raise ValueError(f"standard_quantiles는 길이 {len(alphas)}의 1차원이어야 합니다")
  return quantile_curve_distribution(loc[:, None] + sc[:, None] * z[None, :], alphas, **kwargs)


def standardized_quantiles(z, alphas=ALPHAS):
  """표준화 잔차 표본에서 `Z(α)`를 뽑는다. 창마다 한 번 계산한다."""
  sample = np.asarray(z, dtype=float)
  sample = sample[np.isfinite(sample)]
  if sample.size == 0:
    raise ValueError("표준화 잔차 표본이 비어 있습니다")
  return np.quantile(sample, np.asarray(alphas, dtype=float))


# --------------------------------------------------------------------------------------
# 기대 이득 — 계단을 정확히 적분한다
# --------------------------------------------------------------------------------------


def _cdf_and_partial_moment(distribution, query):
  """`(F(t), ∫_{-∞}^{t} y f(y) dy)` — `query`는 `(행, 질의)`.

  구간 폭이 0인 조각은 원자로 다룬다. 두 값 모두 `t`에 대해 비감소다.
  """
  lower = distribution.edges[:, None, :-1]
  upper = distribution.edges[:, None, 1:]
  mass = distribution.masses[:, None, :]
  point = np.asarray(query, dtype=float)[:, :, None]

  width = upper - lower
  positive = width > 0.0
  covered = np.clip(point, lower, upper)
  safeWidth = np.where(positive, width, 1.0)
  fraction = np.where(positive, (covered - lower) / safeWidth, (point >= lower).astype(float))
  midpoint = np.where(positive, 0.5 * (lower + covered), lower)

  weighted = mass * fraction
  return weighted.sum(axis=-1), (weighted * midpoint).sum(axis=-1)


def expected_utility(distribution, points, mu, *, lower=EVALUATION_RATIO):
  """설계서 12 2.1절의 `u(p)` 기대값. `points`가 `(행, 격자)`면 같은 모양을 돌려준다.

  적분 하한 `lower`는 채점 필터다 — 그 아래 실현은 두 항 모두에 0을 기여한다.
  정규화하지 않는 것이 계약이다(모듈 docstring 2).
  """
  grid = np.asarray(points, dtype=float)
  if grid.ndim != 2 or grid.shape[0] != distribution.rows:
    raise ValueError("points는 (행, 격자) 이어야 하며 행 수가 분포와 같아야 합니다")
  if not np.isscalar(mu) or float(mu) <= 0.0:
    raise ValueError("mu는 양의 스칼라여야 합니다")

  rows = distribution.rows
  cut = np.full((rows, 1), float(lower))
  top = np.full((rows, 1), np.inf)
  cutF, cutPM = _cdf_and_partial_moment(distribution, cut)
  topF, topPM = _cdf_and_partial_moment(distribution, top)

  def restricted(values):
    """하한 `lower`에서 잘린 `(F, PM)`. `values`는 `(행, 격자)`."""
    F, PM = _cdf_and_partial_moment(distribution, np.maximum(values, float(lower)))
    return F - cutF, PM - cutPM

  innerLowF, innerLowPM = restricted(grid - FICR_TIER_EDGES[0])
  innerHighF, innerHighPM = restricted(grid + FICR_TIER_EDGES[0])
  outerLowF, outerLowPM = restricted(grid - FICR_TIER_EDGES[1])
  outerHighF, outerHighPM = restricted(grid + FICR_TIER_EDGES[1])
  atF, atPM = restricted(grid)
  totalF, totalPM = topF - cutF, topPM - cutPM

  earned = FICR_TIER_PRICES[0] * (innerHighPM - innerLowPM) + FICR_TIER_PRICES[1] * (
    (innerLowPM - outerLowPM) + (outerHighPM - innerHighPM)
  )
  priceTerm = earned / (FICR_TIER_PRICES[0] * float(mu))
  absoluteTerm = grid * (2.0 * atF - totalF) - 2.0 * atPM + totalPM
  return priceTerm - absoluteTerm


def _argbest_shift(utility, grid):
  """행마다 최적 격자점. 동률이면 **덜 움직이는 쪽**을 고른다.

  `calibration._argbest()`와 같은 규칙이다. 그리드 순서가 결정에 개입하면 음수부터
  시작하는 격자에서 가장 큰 음수 밀기가 뽑힌다.
  """
  shifts = np.asarray(grid, dtype=float)
  best = utility.max(axis=1, keepdims=True)
  tied = np.abs(utility - best) <= 1e-12
  penalty = np.where(tied, np.abs(shifts)[None, :], np.inf)
  return shifts[np.argmin(penalty, axis=1)]


def optimal_shift(
  distribution, anchor, mu, *, grid=DECISION_GRID, lower=EVALUATION_RATIO, chunk=DEFAULT_CHUNK
):
  """행마다 `anchor + grid` 위에서 `u`를 최대화하는 밀기 폭 `(행,)`.

  `chunk`는 결과를 바꾸지 않는다 — 행 간 연산이 0건이므로 묶음 크기와 무관하게
  같은 값이 나오며, 그것을 `tests/test_decision.py`가 지킨다.
  """
  base = np.asarray(anchor, dtype=float)
  shifts = np.asarray(grid, dtype=float)
  if base.ndim != 1 or base.size != distribution.rows:
    raise ValueError("anchor는 분포의 행 수와 같은 1차원이어야 합니다")
  if base.size == 0:
    return np.empty(0)

  chosen = np.empty(base.size, dtype=float)
  for start in range(0, base.size, int(chunk)):
    stop = min(start + int(chunk), base.size)
    block = RowDistribution(
      edges=distribution.edges[start:stop], masses=distribution.masses[start:stop]
    )
    points = base[start:stop, None] + shifts[None, :]
    chosen[start:stop] = _argbest_shift(expected_utility(block, points, mu, lower=lower), shifts)
  return chosen


def decide(distribution, anchor, mu, **kwargs):
  """`(결정점, 밀기 폭)`. 결정점은 `[0, 1]`로 clip한다 — `Calibration.__call__`과 같다."""
  shift = optimal_shift(distribution, anchor, mu, **kwargs)
  return np.clip(np.asarray(anchor, dtype=float) + shift, 0.0, 1.0), shift


# --------------------------------------------------------------------------------------
# 채점행 정렬 — 예측·실측·행별 부가 배열을 같은 순서로 들고 있는다
# --------------------------------------------------------------------------------------


def scored_rows(labels, index, column):
  """`normalized_terms()`가 남기는 채점행의 **위치 마스크**.

  `calibration.normalized_terms()`는 배열만 돌려주므로 행별 폭이나 분위 곡선을 같은
  순서로 붙일 수 없다. 같은 필터를 여기서 한 번 더 적는 대신 `metrics.py`의 상수를
  그대로 쓰며, 두 경로가 같은 집합을 낸다는 것은 테스트가 지킨다.
  """
  actual = labels.loc[index, column].to_numpy(dtype=float)
  return actual >= CAPACITY_KWH[column] * EVALUATION_RATIO


def scored_mean_actual(labels, index, columns):
  """`μ_g` — 채점행 `y`(정규화)의 그룹 평균. **inner OOF에서만 부른다**(설계서 12 2.3절)."""
  means = {}
  for column in columns:
    capacity = CAPACITY_KWH[column]
    actual = labels.loc[index, column].to_numpy(dtype=float) / capacity
    keep = np.isfinite(actual) & (actual >= EVALUATION_RATIO)
    if not keep.any():
      continue
    means[column] = float(actual[keep].mean())
  if not means:
    raise ValueError("채점행이 있는 그룹이 없습니다")
  return means


def band_transition_between(terms_before, terms_after):
  """단가 밴드 이동 — **두 예측 사이**를 센다 (설계서 12 5.4절, 조건 E).

  `calibration.band_transition()`은 `(무보정 → 보정)` 쌍만 셀 수 있다. 조건 E가
  요구하는 것은 `(통제군 보정 후 → 후보)`이고 둘은 다른 양이다. 반환 프레임의
  모양은 같게 두어 두 표를 나란히 읽을 수 있게 한다.
  """
  rows = []
  for column, (predictedBefore, actual) in terms_before.items():
    predictedAfter, actualAfter = terms_after[column]
    if actual.size == 0:
      continue
    if not np.array_equal(actual, actualAfter):
      raise ValueError(f"{column}의 실측 배열이 두 terms에서 다릅니다 — 행 정렬이 깨졌습니다")
    before = price_band(np.abs(predictedBefore - actual))
    after = price_band(np.abs(predictedAfter - actual))
    moved = before != after
    rows.append(
      {
        "그룹": column,
        "평가 행": int(actual.size),
        "밴드 이동": int(moved.sum()),
        "좋아짐": int((after < before).sum()),
        "나빠짐": int((after > before).sum()),
        "순증": int((after < before).sum() - (after > before).sum()),
        "이동 비율": float(moved.mean()),
      }
    )
  if not rows:
    raise ValueError("채점 가능한 그룹이 없습니다")
  frame = pd.DataFrame(rows).set_index("그룹")
  total = frame[["평가 행", "밴드 이동", "좋아짐", "나빠짐", "순증"]].sum()
  total["이동 비율"] = total["밴드 이동"] / total["평가 행"]
  frame.loc["합계"] = total
  return frame


# --------------------------------------------------------------------------------------
# 학습 배관 — 창마다 피처 파이프라인을 한 번만 조립한다
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowDesign:
  """창 하나의 imputed 설계 행렬. **조립 결과를 여러 fit이 나눠 쓴다** (설계서 12 4.3절).

  `run_window_pooled()`은 조립·학습·예측을 한 번에 하므로 같은 창에 모델을 열세 개
  얹으면 조립을 열세 번 반복한다 — 실측으로 조립이 `7.0`초라 9분이 그냥 나간다.
  이 클래스는 조립만 떼어 낸 것이고, 학습·예측 계산은 `run_window_pooled()`과
  **같아야 한다**. 그 동치성은 `tests/test_decision.py`가 실제 학습으로 지킨다.
  """

  window_name: str
  feature_columns: list
  train_frame: pd.DataFrame
  predict_frame: pd.DataFrame

  def matrix(self, source):
    if source == "train":
      return self.train_frame
    if source == "predict":
      return self.predict_frame
    raise ValueError(f"source는 'train' 또는 'predict'여야 합니다 (받은 {source!r})")

  def design(self, index, targets, *, source):
    """`(target, row)` MultiIndex로 쌓은 설계 행렬."""
    frame = self.matrix(source)
    missing = pd.Index(index).difference(frame.index)
    if len(missing) > 0:
      raise ValueError(f"{source} 행렬에 없는 행이 {len(missing)}개 있습니다")
    subset = frame.loc[pd.Index(index)]
    return _stack_group_rows(subset, subset.index, list(targets))


def build_window_design(
  config,
  window_name,
  train_bounds,
  predict_bounds,
  *,
  labels,
  ldaps,
  gfs,
  turbine_locations=None,
):
  """창의 학습·예측 행렬을 조립한다. `run_window_pooled()`의 앞부분과 같은 계산이다."""
  from sklearn.impute import SimpleImputer

  from baram.feature_pipeline import build_feature_pipeline

  trainStart, trainEnd = train_bounds
  predictStart, predictEnd = predict_bounds
  trainMask = label_mask(labels, trainStart, trainEnd)
  predictMask = label_mask(labels, predictStart, predictEnd)

  pipeline = build_feature_pipeline(
    config,
    train_time_index=labels.loc[trainMask, "kst_dtm"],
    test_time_index=labels.loc[predictMask, "kst_dtm"],
    train_ldaps=weather_slice(ldaps, trainStart, trainEnd),
    train_gfs=weather_slice(gfs, trainStart, trainEnd),
    test_ldaps=weather_slice(ldaps, predictStart, predictEnd),
    test_gfs=weather_slice(gfs, predictStart, predictEnd),
    turbine_locations=turbine_locations if config.uses_spatial else None,
  )
  featureColumns = _shared_feature_columns(pipeline)

  # `keep_empty_features=True`는 `run_window_pooled()`과 같은 이유다 — train 구간에서
  # 전부 NaN인 컬럼이 조용히 사라지면 컬럼 수가 어긋난다.
  imputer = SimpleImputer(strategy="median", keep_empty_features=True)
  trainFrame = pd.DataFrame(
    imputer.fit_transform(pipeline.train_matrix),
    columns=pipeline.feature_columns,
    index=pipeline.train_matrix.index,
  )[featureColumns]
  predictFrame = pd.DataFrame(
    imputer.transform(pipeline.test_matrix),
    columns=pipeline.feature_columns,
    index=pipeline.test_matrix.index,
  )[featureColumns]

  # `build_feature_pipeline()`은 행렬 인덱스를 0부터 다시 매긴다
  # (`feature_pipeline.py:151`의 `reset_index(drop=True)`). `run_window_pooled()`은
  # 위치 정렬에 기대어 마지막에 labels 인덱스를 다시 씌우는데, 여기서는 조립과 학습이
  # 갈라져 있어 **행을 이름으로 골라야** 한다. 위치 정렬을 여기서 한 번 이름으로
  # 바꿔 두면 이후 경로 전체가 labels 인덱스로 통일된다.
  trainFrame.index = labels.loc[trainMask].index
  predictFrame.index = labels.loc[predictMask].index
  return WindowDesign(
    window_name=window_name,
    feature_columns=list(featureColumns),
    train_frame=trainFrame,
    predict_frame=predictFrame,
  )


def stacked_values(frame, columns, *, index=None, scale=None):
  """`(target, row)` MultiIndex Series로 라벨·잔차 등을 쌓는다. NaN은 남긴다."""
  subset = frame if index is None else frame.loc[pd.Index(index)]
  parts = []
  for column in columns:
    values = subset[column].astype(float)
    parts.append(values if scale is None else values / scale[column])
  return pd.concat(parts, keys=list(columns), names=["target", "row"])


def fit_pooled_values(design, values, *, make_estimator, source="train"):
  """`(target, row)` 값으로 pooled 모델을 학습한다. NaN 행은 떨어뜨린다."""
  finite = values.notna().to_numpy()
  if not finite.any():
    raise ValueError("학습할 값이 없습니다")
  targets = list(dict.fromkeys(level for level, _ in values.index[finite]))
  rowIndex = pd.Index(sorted({row for _, row in values.index}))
  matrix = design.design(rowIndex, targets, source=source)
  aligned = values.reindex(matrix.index)
  keep = aligned.notna().to_numpy()
  model = make_estimator()
  model.fit(matrix.loc[keep], aligned.to_numpy()[keep])
  return model


def predict_pooled_values(design, model, index, targets, *, source="predict"):
  """정규화 공간 예측 `(행, target)`. **clip하지 않는다** — 호출 쪽이 정한다."""
  frame = design.matrix(source).loc[pd.Index(index)]
  out = pd.DataFrame(index=frame.index)
  for target in targets:
    block = frame.copy()
    block[GROUP_ID_COLUMN] = GROUP_ID_VALUES[target]
    out[target] = np.asarray(model.predict(block), dtype=float)
  return out


def predict_capacity(design, model, index, targets=TARGET_COLS, *, source="predict"):
  """원단위 예측. `run_window_pooled()`의 마지막 블록과 같은 계산이다."""
  normalized = predict_pooled_values(design, model, index, targets, source=source)
  out = pd.DataFrame(index=normalized.index)
  for target in targets:
    capacity = CAPACITY_KWH[target]
    out[target] = np.clip(normalized[target].to_numpy() * capacity, 0, capacity)
  return out


__all__ = [
  "ALPHAS",
  "DECISION_GRID",
  "SPREAD_FLOOR",
  "RowDistribution",
  "WindowDesign",
  "band_transition_between",
  "build_window_design",
  "decide",
  "expected_utility",
  "fit_pooled_values",
  "location_scale_distribution",
  "monotone_quantiles",
  "optimal_shift",
  "predict_capacity",
  "predict_pooled_values",
  "quantile_curve_distribution",
  "scored_mean_actual",
  "scored_rows",
  "stacked_values",
  "standardized_quantiles",
]
