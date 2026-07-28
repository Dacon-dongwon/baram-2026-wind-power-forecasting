"""DACON BARAM 2026 공식 평가 산식 재현 모듈."""

import numpy as np


TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]

CAPACITY_KWH = {
  "kpx_group_1": 21600,
  "kpx_group_2": 21600,
  "kpx_group_3": 21000,
}

# 채점 대상 필터. 공식 산식은 **모든 행을 채점하지 않는다** — 실제값이 설비용량의 10%
# 미만인 시각은 빠진다(F0에서 26,352행 중 14,531행만 남는다).
#
# 이 값을 상수로 올린 이유는 설계서 06 5.5절 때문이다. 이 필터는 채점 규칙일 뿐 아니라
# **학습 표본을 정렬하는 기준**이기도 하며(M7), 채점 쪽과 학습 쪽이 조용히 갈리면
# "학습을 채점 대상에 맞췄다"는 주장 자체가 무너진다. `calibration.py`·`folds.py`·`gbm.py`가
# 전부 이 상수를 import하므로 값이 갈릴 수 없다.
EVALUATION_RATIO = 0.10


def metric(answer_df, pred_df):
  """공식 노트북의 total_score, 1-NMAE, FICR 계산을 재현한다."""
  group_nmae = []
  group_ficr = []

  with np.errstate(divide="ignore", invalid="ignore"):
    for col in TARGET_COLS:
      actual = answer_df[col].to_numpy(dtype=float)
      forecast = pred_df[col].to_numpy(dtype=float)
      capacity = CAPACITY_KWH[col]

      valid = actual >= capacity * EVALUATION_RATIO

      actual = actual[valid]
      forecast = forecast[valid]

      if actual.size == 0:
        group_nmae.append(np.nan)
        group_ficr.append(np.nan)
        continue

      error_rate = np.abs(forecast - actual) / capacity
      group_nmae.append(np.mean(error_rate))

      unit_price = np.select(
        [error_rate <= 0.06, error_rate <= 0.08],
        [4.0, 3.0],
        default=0.0,
      )

      earned_settlement = np.sum(actual * unit_price)
      max_settlement = np.sum(actual * 4.0)

      group_ficr.append(earned_settlement / max_settlement)

    one_minus_nmae = 1 - np.mean(group_nmae)
    ficr = np.mean(group_ficr)

    total_score = 0.5 * one_minus_nmae + 0.5 * ficr

  return total_score, one_minus_nmae, ficr


def metric_over(answer_df, pred_df, columns):
  """같은 산식을 지정한 그룹 부분집합에만 적용한다.

  Group 3은 2022년 라벨이 없어 검증 구간이 2022인 fold에서는 채점할 수 없다.
  `metric()`은 세 그룹을 고정으로 평균하며 빈 그룹이 있으면 NaN을 돌려주므로,
  그룹 수가 달라지는 fold에는 이 함수를 쓴다. 산식 자체는 동일하고 평균의
  대상만 다르다 — 그룹 수가 다른 점수끼리는 수준을 비교하지 않는다.
  """
  unknown = [column for column in columns if column not in TARGET_COLS]
  if unknown:
    raise ValueError(f"알 수 없는 target 컬럼: {unknown}")

  group_nmae = []
  group_ficr = []

  with np.errstate(divide="ignore", invalid="ignore"):
    for col in columns:
      actual = answer_df[col].to_numpy(dtype=float)
      forecast = pred_df[col].to_numpy(dtype=float)
      capacity = CAPACITY_KWH[col]

      valid = actual >= capacity * EVALUATION_RATIO

      actual = actual[valid]
      forecast = forecast[valid]

      if actual.size == 0:
        continue

      error_rate = np.abs(forecast - actual) / capacity
      group_nmae.append(np.mean(error_rate))

      unit_price = np.select(
        [error_rate <= 0.06, error_rate <= 0.08],
        [4.0, 3.0],
        default=0.0,
      )

      group_ficr.append(np.sum(actual * unit_price) / np.sum(actual * 4.0))

    if not group_nmae:
      raise ValueError("채점 가능한 그룹이 없습니다")

    one_minus_nmae = 1 - np.mean(group_nmae)
    ficr = np.mean(group_ficr)

    total_score = 0.5 * one_minus_nmae + 0.5 * ficr

  return total_score, one_minus_nmae, ficr


__all__ = ["CAPACITY_KWH", "EVALUATION_RATIO", "TARGET_COLS", "metric", "metric_over"]
