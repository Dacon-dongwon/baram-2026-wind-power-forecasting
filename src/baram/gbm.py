"""GBM 후보 estimator와 pooled 학습 경로.

설계서 04 7.1절의 M2(그룹별 GBM)와 M3(pooled GBM + group id)를 구현한다.
M2는 `folds.run_window(..., make_estimator=...)`에 estimator만 갈아끼우면 되므로
여기서는 **estimator 팩토리**와 **pooled 학습 경로**만 제공한다.

하이퍼파라미터는 고정값이다. fold 성적을 보고 조정하면 그 fold가 검증셋이 아니라
학습셋이 되며, 설계서 06 5.1절이 경고한 holdout 과적합이 시작된다
(노트북 15 Decision Box ㉔).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from baram.folds import TRAIN_WINDOWS
from baram.folds import label_mask
from baram.folds import weather_slice
from baram.metrics import CAPACITY_KWH
from baram.metrics import EVALUATION_RATIO
from baram.metrics import TARGET_COLS


# 고정 하이퍼파라미터. 550개 피처에 1.3만 행이라 정규화를 우선한다.
LIGHTGBM_PARAMS = {
  "n_estimators": 800,
  "learning_rate": 0.03,
  "num_leaves": 31,
  "min_child_samples": 30,
  "colsample_bytree": 0.5,
  "subsample": 0.8,
  "subsample_freq": 1,
  "reg_lambda": 1.0,
  "random_state": 42,
  "n_jobs": -1,
  "verbose": -1,
}

# M14가 연 유일한 변형. **`LIGHTGBM_PARAMS`를 고치지 않고 파생 상수를 새로 만든다** —
# 통제군의 아홉 fold 값은 노트북 16·19~22가 비트 동일로 재현하는 계약이고, 원본을
# 건드리면 그 게이트가 전부 깨진다(설계서 14 3.2절).
#
# 바뀌는 것은 `objective` 하나다. 대회 지표 두 성분이 모두 절대오차 계열인데 LightGBM
# 기본값은 `regression`(L2)이라 손실과 지표가 갈려 있었다. 아홉 fold에서
# `Δ(total) +0.002831`(부호 `7/9`·`7/9`)이고, **판정은 조건 E 미달로 기각**이다
# (설계서 14 11절). 이 상수는 채택된 운영 조합이 아니라 S9 제출물을 만드는 경로다.
LIGHTGBM_L1_PARAMS = {**LIGHTGBM_PARAMS, "objective": "l1"}

# 같은 사이클의 둘째 변형. `l1` 위에서 정규화를 푼 조합이며 아홉 fold `Δ(total)`은
# `+0.003091`로 셋 중 가장 크지만 조건 B1이 `6/9`라 **기각**이다(설계서 14 11.1절).
# S12가 재는 것은 점수가 아니라 전이다 — `inner`에서 더 짜낸 쪽(`0.587`)이 덜 짜낸
# `l1`(`0.888`)보다 Public에서도 잃는지 본다(설계서 14 11.4절).
LIGHTGBM_L1_MCS15_PARAMS = {**LIGHTGBM_L1_PARAMS, "min_child_samples": 15}

CATBOOST_PARAMS = {
  "iterations": 1500,
  "learning_rate": 0.03,
  "depth": 6,
  "l2_leaf_reg": 3.0,
  "rsm": 0.5,
  "random_seed": 42,
  "verbose": 0,
  "allow_writing_files": False,
}

# CatBoost의 시드 인자 이름. LightGBM은 `random_state`이고 CatBoost는 `random_seed`다.
CATBOOST_SEED_KEY = "random_seed"

# `BaselineRunConfig.model_params`에 실을 값. `CATBOOST_PARAMS`에서 시드만 뺀 사본이다.
#
# `effective_model_params()`는 모델 종류를 모른 채 `random_state`를 **반드시** 채운다.
# 그대로 두면 기록에 시드 키가 둘 남고, `--seed 43`으로 돌린 실행에서 `random_seed 42`와
# `random_state 43`이 갈린다 — registry가 실제로 학습한 시드와 다른 값을 가리키게 된다.
# 남기는 쪽을 `random_state`로 고른 것은 그 키가 `--seed`와 `metadata["seed"]`에
# 이미 대응돼 있고 `lgbm_pooled` 기록과 같은 모양이기 때문이다.
CATBOOST_RUN_PARAMS = {
  key: value for key, value in CATBOOST_PARAMS.items() if key != CATBOOST_SEED_KEY
}

# pooled 학습에서 그룹을 구분하는 피처 이름.
GROUP_ID_COLUMN = "pooled_group_id"
GROUP_ID_VALUES = {target: index + 1 for index, target in enumerate(TARGET_COLS)}


def make_lightgbm(**overrides):
  """LightGBM estimator 팩토리. 라이브러리는 호출 시점에만 필요하다."""
  from lightgbm import LGBMRegressor

  return LGBMRegressor(**{**LIGHTGBM_PARAMS, **overrides})


def make_lightgbm_l1(**overrides):
  """`objective="l1"` LightGBM 팩토리 (M14 · 설계서 14).

  `make_lightgbm()`과 같은 인자 이름(`random_state`)으로 부를 수 있어야 `train.py`가
  두 갈래를 한 표로 다룰 수 있다. 기본값만 다른 형제 함수다.
  """
  from lightgbm import LGBMRegressor

  return LGBMRegressor(**{**LIGHTGBM_L1_PARAMS, **overrides})


def make_lightgbm_l1_mcs15(**overrides):
  """`objective="l1"` + `min_child_samples=15` 팩토리 (M14 · 설계서 14 11.1절)."""
  from lightgbm import LGBMRegressor

  return LGBMRegressor(**{**LIGHTGBM_L1_MCS15_PARAMS, **overrides})


def make_catboost(**overrides):
  """CatBoost estimator 팩토리. 라이브러리는 호출 시점에만 필요하다.

  **`random_state`를 받으면 `random_seed`로 옮긴다.** 두 이름이 함께 들어가면 CatBoost는
  생성자를 통과시킨 뒤 **`fit()`에서** 터진다 —
  `only one of the parameters random_seed, random_state should be initialized`.
  제출 경로는 estimator를 만든 다음 보정 OOF를 한참 돌리므로 그 자리에서 터지면 몇 분을
  버린다. `make_lightgbm()`과 같은 인자(`random_state`)로 부를 수 있게 하는 것이
  `train.py`가 두 모델을 한 갈래로 다루는 근거이기도 하다.

  둘을 **함께 명시**하는 것은 막는다. 어느 쪽을 이기게 해도 사용자는 자기가 준 값이
  반영됐다고 믿게 되며, 그것은 `--n-estimators`를 pooled에서 막는 것과 같은 이유다.
  **그 검사는 import보다 앞에 둔다** — catboost가 없는 환경에서도 인자 조합은 순수
  파이썬으로 판정할 수 있고, 뒤에 두면 그 계약을 지키는 테스트가 통째로 skip된다.
  """
  if CATBOOST_SEED_KEY in overrides and "random_state" in overrides:
    raise ValueError(
      f"{CATBOOST_SEED_KEY}와 random_state를 함께 지정할 수 없습니다. 시드는 하나만 주세요"
    )

  from catboost import CatBoostRegressor

  params = {**CATBOOST_PARAMS, **overrides}
  if "random_state" in params:
    params[CATBOOST_SEED_KEY] = params.pop("random_state")
  return CatBoostRegressor(**params)


@dataclass(frozen=True)
class PooledRun:
  predictions: pd.DataFrame
  feature_count: int
  trained_targets: tuple
  train_rows: int
  # 아래 둘은 M7이 추가했다. 기본값이 있어야 기존 위치 인자 생성이 깨지지 않는다.
  scored_train_rows: int = 0
  unscored_weight: float = 1.0


@dataclass
class PooledBundle:
  """pooled 모델 하나로 세 target을 예측하는 **제출용** bundle (설계서 04 M8).

  `run_window_pooled()`는 fold 채점용이라 학습한 모델을 버리고 예측만 돌려준다.
  제출은 학습(2022~2024 라벨)과 예측(2025, 라벨 없음)이 **다른 프로세스에서** 일어나므로
  fit된 것을 전부 들고 있는 그릇이 따로 필요하다.

  필드 이름은 `RandomForestBaselineBundle`과 맞춘다 — `registry.build_model_artifact()`가
  bundle에서 `feature_columns`·`train_rows`·`models`를 직접 읽어 metadata를 만들기
  때문이다. 이름이 갈리면 registry를 모델 종류별 갈래로 만들어야 한다.

  `feature_columns`는 imputer를 fit한 **superset**이고(= data profile의 컬럼 순서),
  `pooled_feature_columns`는 모델이 실제로 학습한 컬럼이다. all_group 프리셋에서는
  둘이 같지만, 계약을 이름으로 구분해 둬야 inference가 무엇과 대조하는지 헷갈리지 않는다.

  `calibration`은 `calibration.fit_submission_calibration()`이 만든 **기록 dict**이며
  보정을 쓰지 않았으면 `None`이다. `Calibration` 객체를 그대로 담지 않는 것은 그 안의
  `transform`이 lambda라 pickle되지 않기 때문이고, dict으로 담으면 registry가 같은 값을
  metadata에 실어 **pickle과 sidecar가 갈렸는지 로드 시점에 대조**할 수 있다.
  """

  imputer: object
  model: object
  feature_columns: list
  pooled_feature_columns: list
  train_rows: dict
  trained_targets: tuple
  scored_train_rows: int = 0
  unscored_weight: float = 1.0
  spatial_poolers: dict = None
  calibration: dict = None

  def __post_init__(self):
    if self.spatial_poolers is None:
      self.spatial_poolers = {}

  @property
  def models(self):
    """target → 모델. **셋이 같은 객체를 가리킨다** — pooled는 모델이 하나이기 때문이다.

    `registry.build_model_artifact()`가 `target_model_types`를 채울 때 읽는다.
    """
    return {target: self.model for target in TARGET_COLS}


@dataclass
class CatBoostPooledBundle(PooledBundle):
  """`cat_pooled` 제출 bundle (설계서 10 3.1절).

  **필드도 계산도 예측 경로도 `PooledBundle`과 같다 — 타입만 가른다.** 같은 것을 두고
  클래스를 나눈 이유는 `registry.build_model_artifact()`가 `type(bundle).__name__`을
  그대로 `model_type`으로 적기 때문이다. 한 클래스를 쓰면 registry에서 `lgbm` 실행과
  `cat` 실행이 구분되지 않고, 앙상블 구성원을 나중에 되짚을 때 어느 행이 무엇인지
  알 수 없다. `target_model_types`가 `CatBoostRegressor`를 적기는 하지만 그것은
  sidecar 안쪽이고, registry CSV의 비교용 컬럼은 `model_type` 하나다.

  **상속이 곧 배관이다.** `inference.py`의 `isinstance(bundle, PooledBundle)` 분기가
  상속 덕에 그대로 맞으므로 추론에 갈래를 더하지 않는다 — 계산이 같은데 갈래를 나누면
  두 갈래가 갈라질 자리가 생긴다. 이 관계는 `tests/test_cli.py`가 실제 추론을 돌려
  지킨다.

  **`model_sha256`이 재실행 간에 재현되지 않는다 — CatBoost 쪽만 그렇다.** CatBoost는
  직렬화 blob 안에 매 `fit()`마다 새로 뽑은 `model_guid`를 넣는다. 같은 데이터·같은
  시드·같은 버전으로 두 번 학습하면 **예측은 비트 단위로 같지만** pickle 바이트는
  31자리(`model_guid` 문자열)가 다르고, 그래서 `registry`가 그 바이트로 계산하는
  `model_sha256`과 그것을 품은 `metadata_sha256`이 흔들린다. `LGBMRegressor`는 두 값이
  모두 안정적이다.

  **재현의 정본은 예측이지 pickle이 아니다.** `config_sha256` · `run_id` ·
  제출 CSV의 `submission_sha256`은 `cat_pooled`에서도 재현되며, 이 저장소의 판정은
  전부 그쪽에 걸려 있다. 로드 경로도 안전하다 — `load_registered_model_artifact()`는
  **실제로 기록된 그 바이트**를 registry hash와 대조하기 때문이다.
  블록 3·4에서 `model_sha256`이 달라진 것을 "무언가 바뀌었다"로 읽지 않도록 여기 적어
  둔다. `tests/test_gbm.py`가 이 성질을 값으로 고정한다.
  """


def _shared_columns_from_mapping(target_feature_columns):
  """target별 컬럼 mapping에서 공통 컬럼을 확인하고 돌려준다.

  own_group 프리셋은 target마다 컬럼이 다르므로 그대로는 행을 쌓을 수 없다.
  pooled는 all_group 스코프(또는 공간 피처가 없는 프리셋)에서만 정의된다.
  """
  columns = {target: tuple(target_feature_columns[target]) for target in TARGET_COLS}
  distinct = set(columns.values())
  if len(distinct) != 1:
    raise ValueError(
      "pooled 학습은 세 target이 같은 피처 컬럼을 쓸 때만 가능합니다. "
      "own_group 프리셋은 target별로 컬럼이 다르므로 all_group 프리셋을 쓰세요"
    )
  return list(distinct.pop())


def _shared_feature_columns(pipeline):
  """`FeaturePipeline`·`TrainFeatureBuild` 어느 쪽이든 공통 컬럼을 돌려준다."""
  return _shared_columns_from_mapping(pipeline.target_feature_columns)


def _stack_group_rows(matrix, frame_index, targets):
  """target별로 같은 행렬을 복제하고 group id를 붙여 세로로 쌓는다."""
  blocks = []
  for target in targets:
    block = matrix.copy()
    block[GROUP_ID_COLUMN] = GROUP_ID_VALUES[target]
    block.index = pd.MultiIndex.from_product([[target], frame_index], names=["target", "row"])
    blocks.append(block)
  return pd.concat(blocks)


def run_window_pooled(
  config,
  window_name,
  predict_start,
  predict_end,
  *,
  labels,
  ldaps,
  gfs,
  turbine_locations=None,
  make_estimator=None,
  train_bounds=None,
  unscored_weight=1.0,
):
  """세 그룹을 한 모델로 학습한다 (설계서 04 M3).

  라벨은 **설비용량으로 나눠** capacity factor로 맞춘다. Group 3만 21.0 MW라
  원단위로 쌓으면 모델이 그룹 간 규모 차이를 먼저 학습해 버린다.

  pooled의 실질적 이점은 **학습 라벨이 없는 그룹도 예측할 수 있다**는 것이다.
  Group 3은 2022 라벨이 0행이지만, 2022로 학습한 pooled 모델은 group id만 바꿔
  Group 3을 예측한다. `trained_targets`가 실제로 라벨을 기여한 target을 기록한다.

  `train_bounds`를 주면 `TRAIN_WINDOWS[window_name]` 대신 그 `(시작, 끝)`으로 학습한다.
  M6 calibration이 학습 창 **내부**의 하위 구간으로 OOF를 만들어야 하는데, 그 구간들을
  `TRAIN_WINDOWS`에 등록하면 fold 정의가 파생 구간으로 오염된다 — 창 정의는 계약이므로
  건드리지 않고 호출 시점에만 넘긴다. `window_name`은 그때 표시용 이름이 된다.

  **`unscored_weight`가 설계서 04 M7의 채점 대상 정렬이다.** 공식 산식은 실측이 설비용량의
  10% 이상인 행만 채점하는데(`metrics.EVALUATION_RATIO`) 모델은 전 구간에서 조건부 평균을
  학습하므로, 채점되는 부분집합에서 잔차 평균이 구조적으로 양수가 된다. 라벨을 이미
  capacity factor로 맞춰 두었으므로 그 필터는 정규화 공간에서 `y_cf >= EVALUATION_RATIO`와
  **정확히 같은 집합**이다 — 채점 쪽과 학습 쪽이 같은 상수를 쓴다는 것을 테스트가 지킨다.

  | 값 | arm | 뜻 |
  |----|-----|-----|
  | `1.0` | 통제군 | `sample_weight`를 넘기지 않는다. 현행 경로와 결과가 같아야 한다 |
  | `0.0` | 정렬 | 비채점 행의 가중이 0 — 잎 값과 split gain이 채점 행만 본다 |
  | `0 < w < 1` | 가중 | 비채점 행을 남기되 영향력을 `w`로 줄인다 |

  **행을 지우지 않고 가중을 0으로 두는 것이 중요하다.** `LIGHTGBM_PARAMS`의
  `min_child_samples`는 잎당 **행 개수**이고 `subsample`은 **행 비율**이라 둘 다
  `sample_weight`를 보지 않는다. 행을 지우면 학습 표본이 37~45% 줄면서 유효 정규화 강도가
  함께 바뀌고, 그러면 fold Δ가 "정렬 효과"인지 "표본이 줄어 과적합이 덜해진 것"인지
  구분할 수 없다. 가중 0은 트리를 키우는 제약을 통제군과 같게 두므로 **arm 간 차이가
  `sample_weight` 하나로 남는다.**

  누수가 아니다 — 학습 구간의 실측은 이미 알고 있고, 예측은 여전히 전 행에 대해 낸다.
  금지되는 것은 **평가 구간의 값으로** 통계를 fit하는 것이다 (설계서 06 2.2·5.5절).
  """
  from sklearn.impute import SimpleImputer

  from baram.feature_pipeline import build_feature_pipeline

  make_estimator = make_estimator or make_lightgbm
  if train_bounds is not None:
    train_start, train_end = train_bounds
  else:
    train_start, train_end = TRAIN_WINDOWS[window_name]
  train_mask = label_mask(labels, train_start, train_end)
  predict_mask = label_mask(labels, predict_start, predict_end)

  pipeline = build_feature_pipeline(
    config,
    train_time_index=labels.loc[train_mask, "kst_dtm"],
    test_time_index=labels.loc[predict_mask, "kst_dtm"],
    train_ldaps=weather_slice(ldaps, train_start, train_end),
    train_gfs=weather_slice(gfs, train_start, train_end),
    test_ldaps=weather_slice(ldaps, predict_start, predict_end),
    test_gfs=weather_slice(gfs, predict_start, predict_end),
    turbine_locations=turbine_locations if config.uses_spatial else None,
  )
  feature_columns = _shared_feature_columns(pipeline)

  # `keep_empty_features=True`가 없으면 train 구간에서 전부 NaN인 피처 컬럼이 조용히
  # 사라지고, 바로 아래 DataFrame 생성이 컬럼 수 불일치로 터진다. 등록된 학습 창(6개월
  # 이상)에서는 걸리지 않았지만 M6의 inner OOF는 3개월짜리 구간까지 학습하므로
  # 위험이 커진다. 값이 바뀌는 경우는 없다 — 전부 NaN이던 컬럼이 중앙값 0으로 남을 뿐이다.
  imputer = SimpleImputer(strategy="median", keep_empty_features=True)
  train_imputed = pd.DataFrame(
    imputer.fit_transform(pipeline.train_matrix),
    columns=pipeline.feature_columns,
    index=pipeline.train_matrix.index,
  )[feature_columns]
  predict_imputed = pd.DataFrame(
    imputer.transform(pipeline.test_matrix),
    columns=pipeline.feature_columns,
    index=pipeline.test_matrix.index,
  )[feature_columns]

  train_subset = labels.loc[train_mask]
  trained = [target for target in TARGET_COLS if int(train_subset[target].notna().sum()) > 0]
  if not trained:
    raise ValueError(f"{window_name} 학습 창에 라벨이 있는 target이 없습니다")

  stacked = _stack_group_rows(train_imputed, train_subset.index, trained)
  # 라벨을 설비용량으로 나눠 그룹 간 규모 차이를 제거한다.
  stacked_labels = pd.concat(
    [train_subset[target] / CAPACITY_KWH[target] for target in trained],
    keys=trained,
    names=["target", "row"],
  )
  keep = stacked_labels.notna().to_numpy()
  kept_labels = stacked_labels.to_numpy()[keep]

  # 채점 대상 마스크. 라벨이 capacity factor이므로 `실측 >= 설비용량 x 0.10`과 동치다.
  scored = kept_labels >= EVALUATION_RATIO

  model = make_estimator()
  if unscored_weight == 1.0:
    # 통제군은 `sample_weight`를 아예 넘기지 않는다. 전량 1을 넘기는 것과 수치가 같더라도,
    # 넘기지 않는 쪽만이 노트북 15·16이 돈 그 경로와 같다고 말할 수 있다.
    model.fit(stacked.loc[keep], kept_labels)
  else:
    if not 0.0 <= unscored_weight < 1.0:
      raise ValueError(f"unscored_weight는 [0, 1] 구간이어야 합니다 (받은 값 {unscored_weight})")
    if not scored.any():
      raise ValueError(f"{window_name} 학습 창에 채점 대상 행이 없어 정렬 학습을 할 수 없습니다")
    model.fit(
      stacked.loc[keep],
      kept_labels,
      sample_weight=np.where(scored, 1.0, unscored_weight),
    )

  predictions = pd.DataFrame(index=labels.loc[predict_mask].index)
  for target in TARGET_COLS:
    block = predict_imputed.copy()
    block[GROUP_ID_COLUMN] = GROUP_ID_VALUES[target]
    capacity = CAPACITY_KWH[target]
    predictions[target] = np.clip(model.predict(block) * capacity, 0, capacity)

  return PooledRun(
    predictions=predictions,
    feature_count=len(feature_columns) + 1,
    trained_targets=tuple(trained),
    train_rows=int(keep.sum()),
    scored_train_rows=int(scored.sum()),
    unscored_weight=float(unscored_weight),
  )


def train_pooled_bundle(
  X_train,
  train_frame,
  *,
  target_feature_columns=None,
  make_estimator=None,
  unscored_weight=1.0,
  spatial_poolers=None,
  calibration=None,
  bundle_type=None,
):
  """제출 경로의 pooled 학습 — 모델을 버리지 않고 bundle로 돌려준다 (설계서 04 M8).

  계산은 `run_window_pooled()`의 학습 부분과 같다. **그쪽을 호출하지 않고 같은 순서를
  다시 적은 이유**는 fold 채점 경로가 노트북 15·16·17의 판정 근거를 전부 떠받치고 있어서다 —
  제출 배관을 위해 그 함수를 고치면 이미 확정된 숫자들이 재현되는지를 처음부터 다시
  증명해야 한다. 중복이 조용히 썩는 것은 `tests/test_gbm.py`가 두 경로의 예측을 직접
  대조해서 막는다. 갈라지면 그 테스트가 깨진다.

  `run_window_pooled()`와 입력 형태가 다른 것은 **제출은 라벨이 없는 구간을 예측**하기
  때문이다. fold 경로는 labels 프레임 하나를 train/predict mask로 나누지만, 2025 test
  구간은 그 프레임에 아예 없다.

  `calibration`은 **여기서 fit하지 않는다.** 보정은 학습 창 내부 OOF에서만 fit해야
  하는데(설계서 06 2.2절) 그 절차는 이 함수가 받는 완성된 feature matrix가 아니라
  원자료와 창 경계를 필요로 한다. `calibration.fit_submission_calibration()`이 만든
  기록을 bundle에 실어 나르기만 하며, 적용은 추론 시점이다.

  `bundle_type`은 돌려줄 bundle 클래스이고 기본은 `PooledBundle`이다. `cat_pooled`가
  `CatBoostPooledBundle`을 받는 자리이며 **계산에는 아무 영향이 없다** — 학습 절차를
  정하는 것은 `make_estimator`이고 이 인자가 정하는 것은 registry가 적을 이름뿐이다.
  그래서 기본값으로 부르는 기존 실행은 바이트 단위로 그대로다.
  """
  from sklearn.impute import SimpleImputer

  if len(X_train) != len(train_frame) or not X_train.index.equals(train_frame.index):
    raise ValueError("X_train과 train_frame의 index/행 수가 일치해야 합니다")

  # 학습을 시작하기 전에 막는다. `PooledBundle`의 하위 클래스가 아니면
  # `inference._predict_with_bundle()`의 `isinstance` 분기가 RandomForest 경로로
  # 조용히 떨어지고, 그 사고는 제출 CSV가 나온 뒤에야 드러난다.
  bundle_type = PooledBundle if bundle_type is None else bundle_type
  if not (isinstance(bundle_type, type) and issubclass(bundle_type, PooledBundle)):
    raise ValueError(
      f"bundle_type은 PooledBundle의 하위 클래스여야 합니다 (받은 값: {bundle_type!r})"
    )

  feature_columns = list(X_train.columns)
  mapping = target_feature_columns or {target: feature_columns for target in TARGET_COLS}
  pooled_columns = _shared_columns_from_mapping(mapping)
  unknown = [column for column in pooled_columns if column not in set(feature_columns)]
  if unknown:
    raise ValueError(f"feature matrix에 없는 컬럼: {unknown}")

  make_estimator = make_estimator or make_lightgbm

  # `keep_empty_features=True`는 `run_window_pooled()`와 같은 값을 내기 위한 것이다.
  # 없으면 train 구간에서 전부 NaN인 컬럼이 조용히 사라지고 아래 DataFrame 생성이
  # 컬럼 수 불일치로 터진다.
  imputer = SimpleImputer(strategy="median", keep_empty_features=True)
  train_imputed = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=feature_columns,
    index=X_train.index,
  )[pooled_columns]

  trained = [target for target in TARGET_COLS if int(train_frame[target].notna().sum()) > 0]
  if not trained:
    raise ValueError("학습 창에 라벨이 있는 target이 없습니다")

  stacked = _stack_group_rows(train_imputed, train_frame.index, trained)
  # 라벨을 설비용량으로 나눠 그룹 간 규모 차이를 제거한다.
  stacked_labels = pd.concat(
    [train_frame[target] / CAPACITY_KWH[target] for target in trained],
    keys=trained,
    names=["target", "row"],
  )
  keep = stacked_labels.notna().to_numpy()
  kept_labels = stacked_labels.to_numpy()[keep]

  # 채점 대상 마스크. 라벨이 capacity factor이므로 `실측 >= 설비용량 x 0.10`과 동치다.
  scored = kept_labels >= EVALUATION_RATIO

  model = make_estimator()
  if unscored_weight == 1.0:
    # 통제군은 `sample_weight`를 아예 넘기지 않는다 — `run_window_pooled()`와 같은 이유다.
    model.fit(stacked.loc[keep], kept_labels)
  else:
    if not 0.0 <= unscored_weight < 1.0:
      raise ValueError(f"unscored_weight는 [0, 1] 구간이어야 합니다 (받은 값 {unscored_weight})")
    if not scored.any():
      raise ValueError("학습 창에 채점 대상 행이 없어 정렬 학습을 할 수 없습니다")
    model.fit(
      stacked.loc[keep],
      kept_labels,
      sample_weight=np.where(scored, 1.0, unscored_weight),
    )

  return bundle_type(
    imputer=imputer,
    model=model,
    feature_columns=feature_columns,
    pooled_feature_columns=pooled_columns,
    # registry는 target별 학습 행 수를 기대한다. pooled의 stacked 행 수와 다른 값이며,
    # "이 target의 라벨이 몇 행 기여했는가"가 metadata에 남아야 할 사실이다.
    train_rows={target: int(train_frame[target].notna().sum()) for target in TARGET_COLS},
    trained_targets=tuple(trained),
    scored_train_rows=int(scored.sum()),
    unscored_weight=float(unscored_weight),
    spatial_poolers=dict(spatial_poolers or {}),
    calibration=None if calibration is None else dict(calibration),
  )


def predict_pooled_bundle(bundle, X_predict):
  """bundle의 컬럼 순서로 예측하고 설비용량 범위로 clip한다.

  `run_window_pooled()`의 예측 부분과 같다 — 정규화 예측에 설비용량을 곱하고 `[0, 용량]`으로
  자른다. **학습 라벨이 없던 target도 예측한다**는 pooled의 성질이 여기서 나온다.
  group id만 바꿔 같은 모델에 통과시키기 때문이다.
  """
  missing_columns = [column for column in bundle.feature_columns if column not in X_predict.columns]
  if missing_columns:
    raise ValueError(f"추론 feature 누락: {missing_columns}")

  X_ordered = X_predict[bundle.feature_columns]
  predict_imputed = pd.DataFrame(
    bundle.imputer.transform(X_ordered),
    columns=bundle.feature_columns,
    index=X_predict.index,
  )[bundle.pooled_feature_columns]

  predictions = pd.DataFrame(index=X_predict.index)
  for target in TARGET_COLS:
    block = predict_imputed.copy()
    block[GROUP_ID_COLUMN] = GROUP_ID_VALUES[target]
    capacity = CAPACITY_KWH[target]
    predictions[target] = np.clip(bundle.model.predict(block) * capacity, 0, capacity)
  return predictions


__all__ = [
  "CATBOOST_PARAMS",
  "CATBOOST_RUN_PARAMS",
  "CATBOOST_SEED_KEY",
  "GROUP_ID_COLUMN",
  "GROUP_ID_VALUES",
  "LIGHTGBM_L1_MCS15_PARAMS",
  "LIGHTGBM_L1_PARAMS",
  "LIGHTGBM_PARAMS",
  "CatBoostPooledBundle",
  "PooledBundle",
  "PooledRun",
  "make_catboost",
  "make_lightgbm",
  "make_lightgbm_l1",
  "make_lightgbm_l1_mcs15",
  "predict_pooled_bundle",
  "run_window_pooled",
  "train_pooled_bundle",
]
