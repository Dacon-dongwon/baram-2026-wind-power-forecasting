"""NWP 컬럼에서 물리량(전단·hub-height·밀도·풍력밀도·source spread)을 파생한다.

설계서 08 3.1~3.3절이 컬럼 정의와 가드를 결과 이전에 고정했고, 이 모듈은 그것을
그대로 계산만 한다. **fit 상태를 갖지 않는 순수 함수 둘**로 이루어진다.

  `derive_physics_features`  원시 격자 행 단위 — wind vector 뒤 · 집계 앞
  `derive_source_spread`     집계 시간축 단위 — 두 source가 한 프레임에 오른 뒤

두 함수가 계산 지점이 다른 이유는 편의가 아니라 데이터의 성질이다. `rho`와 `v^3`은
비선형이라 Jensen 부등식으로 집계 순서가 결과를 바꾸므로 **원시 격자**에서 계산해야
`mean/std/min/max`와 IDW pooling이 물리량의 공간 통계가 된다. 반대로 source spread는
LDAPS 16격자와 GFS 9격자에 행 대 행 대응이 없어 **집계 후에만** 정의된다.

결측은 보존한다. calm 가드와 `alpha` clip이 만드는 NaN을 상수로 메우지 않으며, 그
자리는 학습 창에만 fit한 median imputer가 채운다(설계서 06 3절의 fit 경계).
"""

from __future__ import annotations

from dataclasses import dataclass
import numbers
import re

import numpy as np
import pandas as pd

from baram.features.wind_vector import DEFAULT_CALM_SPEED_THRESHOLD


# 건조공기 기체상수 R_d [J/(kg·K)]와 가온도 보정계수. rho = p / (R_d · T · (1 + 0.608 q)).
DRY_AIR_GAS_CONSTANT = 287.05
VIRTUAL_TEMPERATURE_COEFFICIENT = 0.608

# 세 그룹의 hub height가 전부 117 m다(설계서 08 2.1절 — info.xlsx 실측).
HUB_HEIGHT_M = 117.0

# 실측 1~99% 구간(LDAPS -0.368~+0.495 · GFS -0.172~+0.388)을 덮고 꼬리를 자른다.
# 이 값은 fold 성적을 보기 전에 정한 것이며 성적을 보고 조정하지 않는다.
DEFAULT_ALPHA_CLIP = (-0.3, 0.6)

_FEATURE_NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9_]*")


@dataclass(frozen=True)
class PhysicsSourceSpec:
  """한 source의 원시 격자 물리 파생 규격.

  상위 높이 풍속은 두 갈래다. LDAPS는 U/V 성분의 max/min 중점에서 만들어야 하므로
  `upper_component_columns`를 쓰고, GFS는 wind vector가 이미 만든 풍속 컬럼을 그대로
  받는다. `upper_speed_output`이 None인 source는 상위 높이 풍속을 **내부에서만** 쓰고
  노출하지 않는다 — 노출은 P1a의 몫이고 P1b와 기전이 섞이면 arm 판정이 불가능해진다.
  """

  lower_speed_column: str
  lower_height_m: float
  upper_height_m: float
  upper_speed_column: str | None
  upper_component_columns: tuple[str, ...]
  upper_speed_output: str | None
  alpha_output: str
  hub_speed_output: str
  pressure_column: str
  temperature_column: str
  specific_humidity_column: str
  density_output: str
  wind_power_density_output: str


DEFAULT_PHYSICS_SOURCE_SPECS = {
  "ldaps": PhysicsSourceSpec(
    lower_speed_column="windvec_10m_speed",
    lower_height_m=10.0,
    upper_height_m=50.0,
    upper_speed_column=None,
    upper_component_columns=(
      "heightAboveGround_50_50MUmax",
      "heightAboveGround_50_50MUmin",
      "heightAboveGround_50_50MVmax",
      "heightAboveGround_50_50MVmin",
    ),
    upper_speed_output="phys_50m_speed",
    alpha_output="phys_alpha_10_50",
    hub_speed_output="phys_speed_117",
    pressure_column="surface_0_sp",
    temperature_column="heightAboveGround_2_t",
    specific_humidity_column="heightAboveGround_2_q",
    density_output="phys_rho",
    wind_power_density_output="phys_wpd_50",
  ),
  "gfs": PhysicsSourceSpec(
    lower_speed_column="windvec_10m_speed",
    lower_height_m=10.0,
    upper_height_m=100.0,
    upper_speed_column="windvec_100m_speed",
    upper_component_columns=(),
    upper_speed_output=None,
    alpha_output="phys_alpha_10_100",
    hub_speed_output="phys_speed_117",
    pressure_column="surface_0_sp",
    temperature_column="heightAboveGround_2_2t",
    specific_humidity_column="heightAboveGround_2_2sh",
    density_output="phys_rho",
    wind_power_density_output="phys_wpd_100",
  ),
}


@dataclass(frozen=True)
class ScalarSpreadSpec:
  """같은 물리량을 두 source에서 뺀다. LDAPS - GFS 부호를 고정한다."""

  name: str
  ldaps_column: str
  gfs_column: str

  @property
  def required_columns(self):
    return (self.ldaps_column, self.gfs_column)


@dataclass(frozen=True)
class CircularSpreadSpec:
  """풍향은 순환량이라 성분 차가 아니라 원형 거리 `1 - cos(dtheta)`로 잰다.

  입력은 격자 평균된 단위벡터 성분이므로 합성 길이가 1이 아니다. 두 합성벡터를 각각
  정규화한 뒤 내적해야 값이 실제로 `cos(dtheta)`가 된다.
  """

  name: str
  ldaps_sin_column: str
  ldaps_cos_column: str
  gfs_sin_column: str
  gfs_cos_column: str

  @property
  def required_columns(self):
    return (
      self.ldaps_sin_column,
      self.ldaps_cos_column,
      self.gfs_sin_column,
      self.gfs_cos_column,
    )


# 설계서 08 3.3절이 고정한 8개. 여기서 뺀 것과 이유:
#   surface_0_sp  — 두 source의 지면 고도가 415.3 m 달라 차이의 대부분이 지형이다.
#   상대습도       — 정의가 다르다(LDAPS 최대 110.38% · GFS 100.00%에서 절단).
#   단파 복사      — NDNSW는 순(net), dswrf는 하향으로 이름부터 다른 양이다.
DEFAULT_SOURCE_SPREAD_SPECS = (
  ScalarSpreadSpec(
    "spread_speed_10m",
    "ldaps_windvec_10m_speed_mean",
    "gfs_windvec_10m_speed_mean",
  ),
  CircularSpreadSpec(
    "spread_dir_10m",
    "ldaps_windvec_10m_from_sin_mean",
    "ldaps_windvec_10m_from_cos_mean",
    "gfs_windvec_10m_from_sin_mean",
    "gfs_windvec_10m_from_cos_mean",
  ),
  ScalarSpreadSpec(
    "spread_t2m",
    "ldaps_heightAboveGround_2_t_mean",
    "gfs_heightAboveGround_2_2t_mean",
  ),
  ScalarSpreadSpec(
    "spread_q2m",
    "ldaps_heightAboveGround_2_q_mean",
    "gfs_heightAboveGround_2_2sh_mean",
  ),
  ScalarSpreadSpec(
    "spread_prmsl",
    "ldaps_meanSea_0_prmsl_mean",
    "gfs_meanSea_0_prmsl_mean",
  ),
  ScalarSpreadSpec("spread_lcc", "ldaps_etc_0_lcc_mean", "gfs_lowCloudLayer_0_lcc_mean"),
  ScalarSpreadSpec("spread_mcc", "ldaps_etc_0_mcc_mean", "gfs_middleCloudLayer_0_mcc_mean"),
  ScalarSpreadSpec("spread_hcc", "ldaps_etc_0_hcc_mean", "gfs_highCloudLayer_0_hcc_mean"),
)


def _require_frame(frame, label):
  if not isinstance(frame, pd.DataFrame):
    raise TypeError(f"{label}은 pandas DataFrame이어야 합니다")
  if frame.empty:
    raise ValueError(f"{label}은 비어 있을 수 없습니다")
  duplicateColumns = list(frame.columns[frame.columns.duplicated()])
  if duplicateColumns:
    raise ValueError(f"입력 중복 컬럼: {duplicateColumns}")


def _require_calm_threshold(calm_speed_threshold):
  if (
    isinstance(calm_speed_threshold, bool)
    or not isinstance(calm_speed_threshold, numbers.Real)
    or not np.isfinite(calm_speed_threshold)
    or calm_speed_threshold < 0
  ):
    raise ValueError("calm_speed_threshold는 0 이상의 유한한 실수여야 합니다")
  return float(calm_speed_threshold)


def _require_positive(value, label):
  if (
    isinstance(value, bool)
    or not isinstance(value, numbers.Real)
    or not np.isfinite(value)
    or value <= 0
  ):
    raise ValueError(f"{label}은 0보다 큰 유한한 실수여야 합니다")
  return float(value)


def _require_alpha_clip(alpha_clip):
  try:
    lower, upper = tuple(alpha_clip)
  except (TypeError, ValueError) as error:
    raise ValueError("alpha_clip은 (하한, 상한) 두 값이어야 합니다") from error
  for bound in (lower, upper):
    if (
      isinstance(bound, bool)
      or not isinstance(bound, numbers.Real)
      or not np.isfinite(bound)
    ):
      raise ValueError("alpha_clip 경계는 유한한 실수여야 합니다")
  if lower > upper:
    raise ValueError(f"alpha_clip 하한이 상한보다 큽니다: {(lower, upper)}")
  return float(lower), float(upper)


def _require_feature_names(derived_names, frame, label):
  """이름 형식·중복·입력 프레임과의 충돌을 파생 이전에 검사한다."""
  invalidNames = [
    name for name in derived_names if not _FEATURE_NAME_PATTERN.fullmatch(name)
  ]
  if invalidNames:
    raise ValueError(f"{label} 이름 형식 위반: {invalidNames}")
  duplicateNames = sorted(
    name for name in set(derived_names) if derived_names.count(name) > 1
  )
  if duplicateNames:
    raise ValueError(f"중복 파생 feature 이름: {duplicateNames}")
  nameCollisions = [name for name in derived_names if name in frame.columns]
  if nameCollisions:
    raise ValueError(f"파생 feature 이름 충돌: {nameCollisions}")


def _require_real_columns(frame, required_columns, label):
  """필수 컬럼의 존재·실수 dtype·유한성을 한꺼번에 확인한다."""
  columns = list(dict.fromkeys(required_columns))
  missingColumns = [column for column in columns if column not in frame.columns]
  if missingColumns:
    raise ValueError(f"{label} 누락: {missingColumns}")

  invalidDtypes = [
    column
    for column in columns
    if not pd.api.types.is_numeric_dtype(frame[column])
    or pd.api.types.is_bool_dtype(frame[column])
    or pd.api.types.is_complex_dtype(frame[column])
  ]
  if invalidDtypes:
    raise ValueError(f"실수형이 아닌 {label}: {invalidDtypes}")

  infiniteColumns = [
    column
    for column in columns
    if np.isinf(frame[column].to_numpy(dtype=float)).any()
  ]
  if infiniteColumns:
    raise ValueError(f"무한값이 있는 {label}: {infiniteColumns}")
  return columns


def _upper_speed(frame, spec):
  """상위 높이 풍속. LDAPS는 max/min 중점에서 만들고 계약 위반 행은 NaN으로 둔다."""
  if spec.upper_speed_column is not None:
    return frame[spec.upper_speed_column].to_numpy(dtype=float)

  uMax, uMin, vMax, vMin = (
    frame[column].to_numpy(dtype=float) for column in spec.upper_component_columns
  )
  # `max >= min`이 계약이다. train 420,864행 중 2행이 U 성분에서 이를 어긴다.
  # 값을 고쳐 쓰지 않고 NaN으로 둔다 — 노출 컬럼과 내부 v50 양쪽에 같은 가드가 걸린다.
  contractViolated = (uMax < uMin) | (vMax < vMin)
  speed = np.hypot((uMax + uMin) / 2.0, (vMax + vMin) / 2.0)
  return np.where(contractViolated, np.nan, speed)


def _shear_exponent(lower_speed, upper_speed, spec, calm_speed_threshold):
  """alpha = ln(v_up / v_low) / ln(z_up / z_low). 정온이면 NaN으로 둔다."""
  isDefined = (
    np.isfinite(lower_speed)
    & np.isfinite(upper_speed)
    & (lower_speed > calm_speed_threshold)
    & (upper_speed > calm_speed_threshold)
  )
  speedRatio = np.full(len(lower_speed), np.nan, dtype=float)
  np.divide(upper_speed, lower_speed, out=speedRatio, where=isDefined)
  alpha = np.full(len(lower_speed), np.nan, dtype=float)
  np.log(speedRatio, out=alpha, where=isDefined)
  return alpha / np.log(spec.upper_height_m / spec.lower_height_m)


def _air_density(frame, spec):
  """rho = p / (R_d · T · (1 + 0.608 q)). 분모가 유효하지 않으면 NaN으로 둔다."""
  pressure = frame[spec.pressure_column].to_numpy(dtype=float)
  temperature = frame[spec.temperature_column].to_numpy(dtype=float)
  humidity = frame[spec.specific_humidity_column].to_numpy(dtype=float)

  virtualTemperature = temperature * (
    1.0 + VIRTUAL_TEMPERATURE_COEFFICIENT * humidity
  )
  denominator = DRY_AIR_GAS_CONSTANT * virtualTemperature
  density = np.full(len(pressure), np.nan, dtype=float)
  np.divide(pressure, denominator, out=density, where=denominator > 0.0)
  return density


def derive_physics_features(
  frame,
  *,
  source,
  shear=True,
  density=True,
  source_spec=None,
  calm_speed_threshold=DEFAULT_CALM_SPEED_THRESHOLD,
  alpha_clip=DEFAULT_ALPHA_CLIP,
  hub_height_m=HUB_HEIGHT_M,
):
  """원시 grid 행마다 전단·hub-height 풍속(P1a)과 밀도·풍력밀도(P1b)를 덧붙인다.

  `windvec_*_speed`를 입력으로 쓰므로 `derive_wind_vector_features` 뒤에 불러야 하며,
  그 순서는 필수 컬럼 검사로 강제된다. 입력 frame은 바꾸지 않는다.
  """
  if source not in DEFAULT_PHYSICS_SOURCE_SPECS:
    raise ValueError(
      f"지원하지 않는 weather source: {source!r}; "
      f"허용값={list(DEFAULT_PHYSICS_SOURCE_SPECS)}"
    )
  _require_frame(frame, "frame")
  for flag, label in ((shear, "shear"), (density, "density")):
    if not isinstance(flag, bool):
      raise TypeError(f"{label}은 bool이어야 합니다: {flag!r}")
  if not shear and not density:
    raise ValueError("shear·density 중 하나 이상을 켜야 합니다")

  spec = DEFAULT_PHYSICS_SOURCE_SPECS[source] if source_spec is None else source_spec
  if not isinstance(spec, PhysicsSourceSpec):
    raise TypeError("source_spec은 PhysicsSourceSpec이어야 합니다")
  if spec.upper_speed_column is None and len(spec.upper_component_columns) != 4:
    raise ValueError(
      "상위 높이 풍속은 컬럼 하나이거나 max/min 성분 4개여야 합니다: "
      f"{list(spec.upper_component_columns)}"
    )

  threshold = _require_calm_threshold(calm_speed_threshold)
  clipLower, clipUpper = _require_alpha_clip(alpha_clip)
  hubHeight = _require_positive(hub_height_m, "hub_height_m")
  _require_positive(spec.lower_height_m, "lower_height_m")
  _require_positive(spec.upper_height_m, "upper_height_m")
  if spec.upper_height_m == spec.lower_height_m:
    raise ValueError("전단지수는 서로 다른 두 높이를 필요로 합니다")

  derivedNames = []
  if shear:
    if spec.upper_speed_output is not None:
      derivedNames.append(spec.upper_speed_output)
    derivedNames.extend([spec.alpha_output, spec.hub_speed_output])
  if density:
    derivedNames.extend([spec.density_output, spec.wind_power_density_output])
  _require_feature_names(derivedNames, frame, "물리 파생 feature")

  requiredColumns = []
  if spec.upper_speed_column is not None:
    requiredColumns.append(spec.upper_speed_column)
  else:
    requiredColumns.extend(spec.upper_component_columns)
  if shear:
    requiredColumns.append(spec.lower_speed_column)
  if density:
    requiredColumns.extend(
      [spec.pressure_column, spec.temperature_column, spec.specific_humidity_column]
    )
  _require_real_columns(frame, requiredColumns, "물리 파생 필수 컬럼")

  upperSpeed = _upper_speed(frame, spec)
  result = frame.copy(deep=True)

  if shear:
    lowerSpeed = frame[spec.lower_speed_column].to_numpy(dtype=float)
    alpha = _shear_exponent(lowerSpeed, upperSpeed, spec, threshold)
    # clip은 외삽에만 쓰고 alpha 자체는 자르지 않은 값을 노출한다. 자른 값을 노출하면
    # 꼬리 구간의 서로 다른 상태가 한 값으로 뭉개져 트리가 그 축을 못 쓴다.
    clippedAlpha = np.clip(alpha, clipLower, clipUpper)
    if spec.upper_speed_output is not None:
      result[spec.upper_speed_output] = upperSpeed
    result[spec.alpha_output] = alpha
    result[spec.hub_speed_output] = upperSpeed * np.power(
      hubHeight / spec.upper_height_m,
      clippedAlpha,
    )

  if density:
    airDensity = _air_density(frame, spec)
    result[spec.density_output] = airDensity
    # v^3 단독 컬럼은 만들지 않는다 — 단조 변환이라 트리에 정확히 0을 더한다.
    result[spec.wind_power_density_output] = 0.5 * airDensity * upperSpeed**3

  return result


def source_spread_feature_names(specs=None):
  """`derive_source_spread`가 덧붙이는 컬럼 이름을 정의 순서대로 돌려준다."""
  resolved = DEFAULT_SOURCE_SPREAD_SPECS if specs is None else tuple(specs)
  return tuple(spec.name for spec in resolved)


def _scalar_spread(frame, spec):
  return (
    frame[spec.ldaps_column].to_numpy(dtype=float)
    - frame[spec.gfs_column].to_numpy(dtype=float)
  )


def _circular_spread(frame, spec, calm_speed_threshold):
  """1 - cos(dtheta). 두 합성벡터를 정규화한 뒤 내적한다. 값 범위는 [0, 2]다."""
  ldapsSin = frame[spec.ldaps_sin_column].to_numpy(dtype=float)
  ldapsCos = frame[spec.ldaps_cos_column].to_numpy(dtype=float)
  gfsSin = frame[spec.gfs_sin_column].to_numpy(dtype=float)
  gfsCos = frame[spec.gfs_cos_column].to_numpy(dtype=float)

  ldapsNorm = np.hypot(ldapsSin, ldapsCos)
  gfsNorm = np.hypot(gfsSin, gfsCos)
  # 합성 길이가 0에 가까우면 격자들이 방향에 합의하지 않은 것이고 평균 방향이 없다.
  isDefined = (
    np.isfinite(ldapsNorm)
    & np.isfinite(gfsNorm)
    & (ldapsNorm > calm_speed_threshold)
    & (gfsNorm > calm_speed_threshold)
  )
  cosineDelta = np.full(len(ldapsSin), np.nan, dtype=float)
  np.divide(
    ldapsSin * gfsSin + ldapsCos * gfsCos,
    ldapsNorm * gfsNorm,
    out=cosineDelta,
    where=isDefined,
  )
  return 1.0 - np.clip(cosineDelta, -1.0, 1.0)


def derive_source_spread(
  aggregated_frame,
  *,
  specs=None,
  calm_speed_threshold=DEFAULT_CALM_SPEED_THRESHOLD,
):
  """집계 시간축에서 LDAPS - GFS source spread(P1c)를 덧붙인다.

  LDAPS 16격자와 GFS 9격자는 행 대 행 대응이 없으므로 이 양은 두 source가 같은
  시간축에 오른 **집계 후**에만 정의된다. 입력 frame은 바꾸지 않는다.
  """
  _require_frame(aggregated_frame, "aggregated_frame")
  threshold = _require_calm_threshold(calm_speed_threshold)

  resolved = DEFAULT_SOURCE_SPREAD_SPECS if specs is None else tuple(specs)
  if not resolved:
    raise ValueError("specs는 하나 이상의 spread 규격을 가져야 합니다")
  unsupported = [
    spec for spec in resolved
    if not isinstance(spec, (ScalarSpreadSpec, CircularSpreadSpec))
  ]
  if unsupported:
    raise TypeError("specs의 원소는 ScalarSpreadSpec 또는 CircularSpreadSpec이어야 합니다")

  derivedNames = [spec.name for spec in resolved]
  _require_feature_names(derivedNames, aggregated_frame, "source spread feature")

  requiredColumns = [column for spec in resolved for column in spec.required_columns]
  _require_real_columns(aggregated_frame, requiredColumns, "source spread 필수 컬럼")

  result = aggregated_frame.copy(deep=True)
  for spec in resolved:
    if isinstance(spec, CircularSpreadSpec):
      result[spec.name] = _circular_spread(aggregated_frame, spec, threshold)
    else:
      result[spec.name] = _scalar_spread(aggregated_frame, spec)
  return result


__all__ = [
  "DEFAULT_ALPHA_CLIP",
  "DEFAULT_PHYSICS_SOURCE_SPECS",
  "DEFAULT_SOURCE_SPREAD_SPECS",
  "DRY_AIR_GAS_CONSTANT",
  "HUB_HEIGHT_M",
  "VIRTUAL_TEMPERATURE_COEFFICIENT",
  "CircularSpreadSpec",
  "PhysicsSourceSpec",
  "ScalarSpreadSpec",
  "derive_physics_features",
  "derive_source_spread",
  "source_spread_feature_names",
]
