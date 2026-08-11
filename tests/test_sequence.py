"""시퀀스 신경망과 SCADA 보조 타깃 검증 (설계서 13 M13).

**이 파일이 지키는 계약은 여섯이다.**

1. **손실이 공식 산식의 soft 판이다** — `τ → 0`이면 `L_total`이
   `0.5 − metrics.metric_over()`와 `1e-9` 안에서 같다. 이것이 성립하지 않으면 "총점을
   직접 최소화한다"는 M13의 주장 자체가 무너진다.
2. **보고 경로는 언제나 `metrics.py`의 계단이다** — `hard_scores()`가
   `metric_over()`와 비트 단위로 같다. soft-`π`가 채점에 새면 설계서 12 10.10절의
   단위 버그와 같은 종류가 된다.
3. **블록 경계를 assert가 지킨다** — 여섯 학습 창의 완전 블록 수가 설계서 13 3.1절의
   등록값과 같고, 예측 경계를 넓히면 불완전 블록이 0이 된다.
4. **망 동일성** — 네 arm의 공유 파라미터 초기값이 비트 동일하고 파라미터 수가
   등록값과 같다. 모듈 생성 순서를 뒤집으면 깨진다.
5. **보조 경로가 추론에 새지 않는다** — 보조 헤드를 떼도 주 헤드 출력이 비트 동일하다.
6. **같은 seed·스레드로 두 번 학습하면 비트 동일하다** — 조건 A ㉯가 성립할 수 있는
   체제인지를 값으로 확인한다.

torch가 없는 환경에서는 통째로 skip한다. `baram`의 다른 경로는 이 모듈을 import하지
않으므로 나머지 테스트에는 영향이 없다.
"""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from baram.calibration import decompose_normalized
from baram.decision import ALPHAS
from baram.folds import FOLDS
from baram.folds import TRAIN_WINDOWS
from baram.metrics import CAPACITY_KWH
from baram.metrics import TARGET_COLS
from baram.metrics import metric_over
from baram.sequence import ARM_SPECS
from baram.sequence import AUX_WEIGHT
from baram.sequence import BLOCK_HOURS
from baram.sequence import EPSILON_REPRO_LIMIT
from baram.sequence import PARAMETER_COUNTS
from baram.sequence import SCADA_CHANNELS
from baram.sequence import SCADA_RATED_KWH
from baram.sequence import SCADA_SPIKE_LIMIT
from baram.sequence import SCADA_TURBINES
from baram.sequence import SEQUENCE_PARAMS
from baram.sequence import SEQUENCE_SEED
from baram.sequence import SOFT_TAU
from baram.sequence import TORCH_THREADS
from baram.sequence import TORCH_VERSION
from baram.sequence import TRAINED_ARMS
from baram.sequence import SequenceNet
from baram.sequence import all_nan_row_count
from baram.sequence import assert_aux_head_isolated
from baram.sequence import assert_block_assembly
from baram.sequence import assert_loss_health
from baram.sequence import assert_no_scada_features
from baram.sequence import assert_scada_scale
from baram.sequence import assert_shared_initialisation
from baram.sequence import assert_utilisation
from baram.sequence import block_bounds
from baram.sequence import block_start_of
from baram.sequence import build_arm_model
from baram.sequence import build_block_layout
from baram.sequence import count_parameters
from baram.sequence import describe_blocks
from baram.sequence import flatten_blocks
from baram.sequence import hard_scores
from baram.sequence import load_scada_hourly
from baram.sequence import missing_forecast_hours
from baram.sequence import pinball_loss
from baram.sequence import scada_group_energy
from baram.sequence import scada_scale_ratios
from baram.sequence import scored_index
from baram.sequence import shared_state_hash
from baram.sequence import soft_price
from baram.sequence import soft_total_loss
from baram.sequence import stack_blocks
from baram.sequence import standardise
from baram.sequence import train_arm


# 설계서 13 3.1절이 등록한 창별 완전 블록 수. 실측이며 다시 재지 않는다.
REGISTERED_COMPLETE_BLOCKS = {
  "W_2022_2023": 729,
  "W_2023": 364,
  "W_2023_2024H1": 546,
  "W_2022_2023H1": 545,
  "W_2024": 365,
  "W_2022": 364,
}


def makeSample(rows=600, seed=0, missingGroup=None):
  """`(예측, 실측)` 정규화 표본. 채점행과 비채점행이 섞여 있다."""
  generator = np.random.default_rng(seed)
  actual = generator.uniform(0.0, 1.0, size=(rows, len(TARGET_COLS)))
  predicted = np.clip(actual + generator.normal(0.0, 0.07, size=actual.shape), 0.0, 1.0)
  if missingGroup is not None:
    actual[:, missingGroup] = np.nan
  return predicted, actual


def toFrames(predicted, actual):
  """`metric_over()`가 받는 원단위 프레임 짝."""
  answer = pd.DataFrame(
    {column: actual[:, index] * CAPACITY_KWH[column] for index, column in enumerate(TARGET_COLS)}
  )
  forecast = pd.DataFrame(
    {column: predicted[:, index] * CAPACITY_KWH[column] for index, column in enumerate(TARGET_COLS)}
  )
  return answer, forecast


# --------------------------------------------------------------------------------------
# 사전 등록 상수 — 리터럴로 못 박는다
# --------------------------------------------------------------------------------------


def testPreRegisteredHyperparametersArePinnedToTheirLiteralValues():
  """**리터럴로 못 박는다.** 파생 dict끼리 비교하면 둘이 함께 바뀔 때 통과한다.

  설계서 13 7절이 금지한 것은 "하이퍼파라미터를 fold 점수로 조정"이고, 그 금지가
  내용을 가지려면 값이 바뀔 때 여기서 깨져야 한다.
  """
  assert SEQUENCE_PARAMS == {
    "projection": 128,
    "hidden": 128,
    "layers": 2,
    "dropout": 0.1,
    "epochs": 400,
    "learning_rate": 3e-3,
    "weight_decay": 1e-2,
  }
  assert SOFT_TAU == 0.01
  assert AUX_WEIGHT == 0.3
  assert SEQUENCE_SEED == 42
  assert TORCH_THREADS == 16
  assert TORCH_VERSION == "2.9.1+cpu"
  assert EPSILON_REPRO_LIMIT == 0.0001741
  assert PARAMETER_COUNTS == {"N1": 730_755, "N2": 735_124, "D1": 730_755, "D2": 737_694}


def testDiagnosticArmD3IsNotATrainedArm():
  """D3는 D1 예측에 통제군 `b`를 얹을 뿐이라 학습이 0회다 (설계서 13 4.3절)."""
  assert "D3" not in ARM_SPECS
  assert TRAINED_ARMS == ("N1", "N2", "D1", "D2")
  assert [key for key, spec in ARM_SPECS.items() if spec.candidate] == ["N1", "N2"]


def testQuantileArmHeadMatchesThreeGroupsTimesTenAlphas():
  assert ARM_SPECS["D2"].main_outputs == len(TARGET_COLS) * len(ALPHAS)
  assert ARM_SPECS["N2"].aux_outputs == SCADA_CHANNELS == 17


# --------------------------------------------------------------------------------------
# 손실 — 공식 산식의 soft 판
# --------------------------------------------------------------------------------------


def testSoftPriceDecomposesTheOfficialStepExactly():
  """`π(e) = 3·1[e ≤ 0.08] + 1·1[e ≤ 0.06]`이 `metrics.py`의 `np.select`와 같다."""
  error = np.linspace(0.0, 0.2, 4001)
  official = np.select([error <= 0.06, error <= 0.08], [4.0, 3.0], default=0.0)
  decomposed = 3.0 * (error <= 0.08) + 1.0 * (error <= 0.06)
  assert np.array_equal(official, decomposed)


def testSoftPriceConvergesToTheStepAsTauShrinks():
  # 경계에서 멀리 떨어진 점만 본다 — 경계 두 점은 중점으로 수렴하는 것이 정의다.
  error = torch.tensor([0.0, 0.03, 0.05, 0.07, 0.09, 0.30], dtype=torch.float64)
  official = np.select(
    [error.numpy() <= 0.06, error.numpy() <= 0.08], [4.0, 3.0], default=0.0
  )
  approximated = soft_price(error, tau=1e-5).numpy()
  assert np.allclose(approximated, official, atol=1e-6)


def testSoftPriceAtTheRegisteredTauReproducesTheDesignTable():
  """설계서 13 2.3절 표의 `τ = 0.01` 행 — `e` = 0.03 / 0.07 / 0.12 → 3.93 / 2.46 / 0.06."""
  error = torch.tensor([0.03, 0.07, 0.12], dtype=torch.float64)
  values = soft_price(error, tau=SOFT_TAU).numpy()
  assert np.allclose(values, [3.93, 2.46, 0.06], atol=0.005)


def testSoftTotalLossConvergesToHalfMinusOfficialTotal():
  """`L_total = 0.5 − (total의 soft 판)`. `τ → 0`이면 공식 total과 만난다."""
  predicted, actual = makeSample()
  index = scored_index(actual)
  loss = float(
    soft_total_loss(
      torch.tensor(predicted, dtype=torch.float64),
      torch.tensor(actual, dtype=torch.float64),
      index,
      tau=1e-6,
    )
  )
  total = metric_over(*toFrames(predicted, actual), TARGET_COLS)[0]
  assert loss == pytest.approx(0.5 - total, abs=1e-9)


def testSoftTotalLossFirstTermIsTheNmaeArmD1Uses():
  """D1의 손실은 `L_total`의 첫 항만 — `0.5 × 그룹 평균 오차율`이다."""
  predicted, actual = makeSample(seed=1)
  index = scored_index(actual)
  loss = float(
    soft_total_loss(
      torch.tensor(predicted, dtype=torch.float64),
      torch.tensor(actual, dtype=torch.float64),
      index,
      include_ficr=False,
    )
  )
  oneMinusNmae = metric_over(*toFrames(predicted, actual), TARGET_COLS)[1]
  assert loss == pytest.approx(0.5 * (1.0 - oneMinusNmae), abs=1e-12)


def testHardScoresUseTheOfficialStepNotTheSoftSurrogate():
  """보고·판정 경로는 `metrics.py`의 계단이다 — soft-`π`는 여기 오지 않는다.

  정규화 공간 구현(`calibration.decompose_normalized()`)과는 **비트 단위로** 같아야
  하고, 원단위 `metric_over()`와는 나눗셈 순서가 달라 마지막 2 ULP까지만 같다.
  `calibration.score_normalized()`가 이미 같은 관계에 있다.
  """
  predicted, actual = makeSample(seed=2)
  index = scored_index(actual)
  computed = hard_scores(predicted, actual, index)

  # `decompose_normalized()`는 **채점행만** 담긴 terms를 받는다.
  terms = {
    column: (predicted[rows.numpy(), position], actual[rows.numpy(), position])
    for position, (column, rows) in enumerate(zip(index.columns, index.rows))
  }
  assert computed == decompose_normalized(terms)
  assert computed == pytest.approx(metric_over(*toFrames(predicted, actual), TARGET_COLS), abs=1e-12)


def testScoredIndexDropsGroupsWithoutLabelsSoGIsTwoForW2022():
  """`W_2022`에는 Group 3 라벨이 한 행도 없다 — `G = 3` 고정이면 손실이 `NaN`이 된다."""
  predicted, actual = makeSample(seed=3, missingGroup=2)
  index = scored_index(actual)
  assert index.groups == 2
  assert index.columns == ("kpx_group_1", "kpx_group_2")
  loss = soft_total_loss(
    torch.tensor(predicted, dtype=torch.float64),
    torch.tensor(actual, dtype=torch.float64),
    index,
  )
  assert bool(torch.isfinite(loss))


def testScoredIndexRejectsAWindowWithoutAnyScoredRow():
  actual = np.full((20, 3), 0.01)
  with pytest.raises(ValueError, match="채점행"):
    scored_index(actual)


def testPinballLossMatchesADirectReference():
  """분위 손실은 **전 행**에서 낸다 (설계서 13 결정 로그 13)."""
  generator = np.random.default_rng(5)
  rows, groups, levels = 40, 3, len(ALPHAS)
  actual = generator.uniform(0.0, 1.0, size=(rows, groups))
  actual[3, 1] = np.nan
  quantiles = generator.uniform(0.0, 1.0, size=(rows, groups, levels))
  mask = np.isfinite(actual)

  alphas = np.asarray(ALPHAS, dtype=float)
  reference = []
  for row in range(rows):
    for group in range(groups):
      if not mask[row, group]:
        continue
      for position, alpha in enumerate(alphas):
        difference = actual[row, group] - quantiles[row, group, position]
        reference.append(max(alpha * difference, (alpha - 1.0) * difference))

  computed = float(
    pinball_loss(
      torch.tensor(quantiles, dtype=torch.float64),
      torch.tensor(np.nan_to_num(actual), dtype=torch.float64),
      torch.tensor(mask),
      torch.tensor(alphas, dtype=torch.float64),
    )
  )
  assert computed == pytest.approx(float(np.mean(reference)), abs=1e-12)


# --------------------------------------------------------------------------------------
# 블록 조립 (설계서 13 3.3절)
# --------------------------------------------------------------------------------------


def testBlockStartFoldsBothEndsOfTheSameForecastBlock():
  """`D 01:00`과 `D+1 00:00`이 같은 블록이다 — 한 예보 발표가 정확히 24시간이다."""
  assert block_start_of("2024-03-05 01:00") == pd.Timestamp("2024-03-05 01:00")
  assert block_start_of("2024-03-06 00:00") == pd.Timestamp("2024-03-05 01:00")
  assert block_start_of("2024-03-05 13:00") == pd.Timestamp("2024-03-05 01:00")


@pytest.mark.parametrize("window", sorted(REGISTERED_COMPLETE_BLOCKS))
def testTrainWindowsHaveTheRegisteredCompleteBlockCount(window):
  """설계서 13 3.1절이 등록한 창별 완전 블록 수를 시간축에서 다시 센다."""
  start, end = TRAIN_WINDOWS[window]
  layout = build_block_layout(pd.date_range(start, end, freq="h"))
  assert layout.blocks == REGISTERED_COMPLETE_BLOCKS[window]
  assert layout.rows == layout.blocks * BLOCK_HOURS


@pytest.mark.parametrize("fold", sorted(FOLDS))
def testWideningPredictBoundsRemovesEveryPartialBlock(fold):
  """예측 경계를 블록 경계까지 넓히면 불완전 블록이 0이 된다 (결정 로그 15)."""
  spec = FOLDS[fold]
  narrow = build_block_layout(pd.date_range(spec.valid_start, spec.valid_end, freq="h"))
  assert len(narrow.dropped_starts) > 0

  start, end = block_bounds(spec.valid_start, spec.valid_end)
  widened = build_block_layout(pd.date_range(start, end, freq="h"), require_complete=True)
  summary = describe_blocks(widened)
  assert summary["버린 블록"] == 0
  assert summary["시작 01시"] and summary["끝 00시"] and summary["span 23시간"]
  # 넓힌 구간은 fold의 검증 구간을 **전부 덮는다** — 채점 행 집합이 줄면 안 된다.
  assert pd.Timestamp(start) <= pd.Timestamp(spec.valid_start)
  assert pd.Timestamp(end) >= pd.Timestamp(spec.valid_end)


def testRequireCompleteRefusesAPartialBlock():
  times = pd.date_range("2024-01-01 00:00", "2024-01-03 12:00", freq="h")
  with pytest.raises(RuntimeError, match="불완전 블록"):
    build_block_layout(times, require_complete=True)


def testDuplicateTimestampsAreRefused():
  times = pd.DatetimeIndex(list(pd.date_range("2024-01-01 01:00", periods=24, freq="h")) * 2)
  with pytest.raises(ValueError, match="중복 시각"):
    build_block_layout(times)


def testStackAndFlattenRoundTripPreservesRowIdentity():
  """행의 정체성은 `time_index`의 위치 순서 하나에 걸려 있다 — 왕복이 그것을 지킨다."""
  times = pd.date_range("2024-01-01 01:00", periods=24 * 5, freq="h")
  index = pd.Index([f"r{position}" for position in range(len(times))])
  frame = pd.DataFrame(
    np.arange(len(times) * 4, dtype=float).reshape(len(times), 4),
    index=index,
    columns=list("abcd"),
  )
  # 일부러 뒤섞어 넣는다 — 조립이 시간 오름차순 입력에만 기대면 안 된다.
  shuffled = np.random.default_rng(0).permutation(len(times))
  layout = build_block_layout(times[shuffled], index[shuffled])
  tensor = stack_blocks(frame, layout)
  assert tensor.shape == (5, BLOCK_HOURS, 4)
  restored = flatten_blocks(tensor, layout, frame.columns)
  pd.testing.assert_frame_equal(
    restored.sort_index(key=lambda values: values.str[1:].astype(int)),
    frame.astype(np.float32),
    check_dtype=False,
  )


def testMissingForecastHoursFindsTheRowsThatWouldAssembleAllNaN():
  """전 컬럼 NaN 행을 **원인 쪽**에서 잡는다 — left merge가 못 찾는 시각이다."""
  wanted = pd.date_range("2024-01-01 01:00", periods=48, freq="h")
  covered = pd.DataFrame({"forecast_kst_dtm": wanted[:40]})
  gaps = missing_forecast_hours(wanted, {"ldaps": covered})
  assert len(gaps["ldaps"]) == 8
  assert not missing_forecast_hours(wanted, {"ldaps": pd.DataFrame({"forecast_kst_dtm": wanted})})


def testAllNanRowCountSeesOnlyFullyEmptyRows():
  frame = pd.DataFrame({"a": [1.0, np.nan, np.nan], "b": [2.0, 3.0, np.nan]})
  assert all_nan_row_count(frame) == 1


def testBlockAssemblyGateStopsOnUncoveredForecastHours():
  start, end = block_bounds("2024-01-01 00:00", "2024-01-10 23:00")
  times = pd.date_range(start, end, freq="h")
  layout = build_block_layout(times, require_complete=True)
  frames = {"ldaps": pd.DataFrame({"forecast_kst_dtm": times[:-24]})}
  with pytest.raises(RuntimeError, match="게이트 ②"):
    assert_block_assembly(layout, time_index=times, weather_frames=frames)


# --------------------------------------------------------------------------------------
# 망 동일성 (게이트 ⑤)
# --------------------------------------------------------------------------------------


def testEveryArmMatchesItsRegisteredParameterCount():
  models = {arm: build_arm_model(arm, 550) for arm in TRAINED_ARMS}
  for arm, model in models.items():
    assert count_parameters(model) == PARAMETER_COUNTS[arm]


def testSharedTrunkInitialisesBitIdenticallyAcrossArms():
  """`N2 − N1`이 SCADA 효과여야 한다 — 공유 초기값이 갈리면 시드 차이를 싣는다."""
  models = {arm: build_arm_model(arm, 550) for arm in TRAINED_ARMS}
  table = assert_shared_initialisation(models)
  assert table["공유 해시"].nunique() == 1


def testFlippedModuleCreationOrderBreaksTheSharedInitialisationGate():
  """게이트 ⑤가 실제로 무엇을 잡는지 — 보조 헤드를 먼저 만들면 난수 소비가 밀린다."""

  class FlippedNet(nn.Module):
    def __init__(self, n_features, params):
      super().__init__()
      hidden, projection = params["hidden"], params["projection"]
      # 순서 위반: arm 고유 헤드를 공유 몸통보다 먼저 만든다.
      self.aux_head = nn.Linear(2 * hidden, 17)
      self.projection = nn.Linear(n_features, projection)
      self.lstm = nn.LSTM(
        projection,
        hidden,
        num_layers=params["layers"],
        batch_first=True,
        bidirectional=True,
        dropout=params["dropout"],
      )
      self.head = nn.Linear(2 * hidden, 3)

  torch.manual_seed(SEQUENCE_SEED)
  flipped = FlippedNet(550, SEQUENCE_PARAMS)
  correct = build_arm_model("N2", 550)
  assert count_parameters(flipped) == PARAMETER_COUNTS["N2"]
  assert shared_state_hash(flipped) != shared_state_hash(correct)
  with pytest.raises(RuntimeError, match="게이트 ⑤"):
    assert_shared_initialisation({"N1": build_arm_model("N1", 550), "N2": flipped})


def testParameterCountDriftIsRefused():
  wide = SequenceNet(550, main_outputs=3, aux_outputs=0, params={**SEQUENCE_PARAMS, "hidden": 96})
  with pytest.raises(RuntimeError, match="파라미터 수"):
    assert_shared_initialisation({"N1": wide})


# --------------------------------------------------------------------------------------
# 보조 경로 격리 (게이트 ④)
# --------------------------------------------------------------------------------------


def testScadaColumnsInTheFeatureMatrixAreRefused():
  assert assert_no_scada_features(["calendar_hour", "ldaps_ws_mean"]) == 0
  with pytest.raises(RuntimeError, match="게이트 ④㉮"):
    assert_no_scada_features(["calendar_hour", "vestas_wtg01_power_kw10m"])


def testRemovingTheAuxHeadLeavesTheMainHeadBitIdentical():
  model = build_arm_model("N2", 24)
  features = torch.from_numpy(
    np.random.default_rng(0).normal(size=(6, BLOCK_HOURS, 24)).astype("float32")
  )
  assert assert_aux_head_isolated(model, features) is True


def testAuxHeadIsolationGateCatchesAMainHeadThatConsumesTheAuxPath():
  """검사를 "그래프에 SCADA가 없는가"로 두면 공허하다 — 실제로 갈라졌는지를 본다."""

  class LeakyNet(SequenceNet):
    def forward(self, features):
      hidden = self.dropout(self.activation(self.projection(features)))
      hidden, _ = self.lstm(hidden)
      aux = self.aux_head(hidden)
      # 주 헤드가 보조 경로를 소비한다 — 이것이 잡혀야 한다.
      return self.head(hidden) + 0.01 * aux[..., :3], aux

  torch.manual_seed(SEQUENCE_SEED)
  leaky = LeakyNet(24, main_outputs=3, aux_outputs=17)
  features = torch.from_numpy(
    np.random.default_rng(1).normal(size=(4, BLOCK_HOURS, 24)).astype("float32")
  )
  with pytest.raises(RuntimeError, match="게이트 ④㉯"):
    assert_aux_head_isolated(leaky, features)


# --------------------------------------------------------------------------------------
# SCADA 보조 타깃 (설계서 13 3.4절)
# --------------------------------------------------------------------------------------


def makeScadaFrames(*, hours=4, spike=False, dropSlot=False, negative=True):
  """10분 6슬롯짜리 합성 SCADA. 시간 규약은 실제 파일과 같은 **구간 종료**다."""
  times = pd.date_range("2023-01-01 00:10", periods=hours * 6, freq="10min")
  vestas = pd.DataFrame({"kst_dtm": times})
  for index in range(1, 13):
    vestas[f"vestas_wtg{index:02d}_power_kw10m"] = np.full(len(times), 100.0 + index)
  unison = pd.DataFrame({"kst_dtm": times})
  for index in range(1, 6):
    unison[f"unison_wtg{index:02d}_power_kw10m"] = np.full(len(times), 200.0 + index)
  if negative:
    vestas.loc[0, "vestas_wtg01_power_kw10m"] = -7.0
  if spike:
    vestas.loc[1, "vestas_wtg02_power_kw10m"] = 99_999.0
  if dropSlot:
    unison.loc[2, "unison_wtg03_power_kw10m"] = np.nan
  return vestas, unison


def testScadaHourlyUsesTheIntervalEndConventionAndSixSlots():
  vestas, unison = makeScadaFrames(hours=3, negative=False)
  hourly = load_scada_hourly(vestas, unison)
  assert list(hourly.index) == list(pd.date_range("2023-01-01 01:00", periods=3, freq="h"))
  assert list(hourly.columns) == list(SCADA_TURBINES)
  # 6슬롯 합 / 정격 시간 에너지 = capacity factor.
  assert hourly["vestas_wtg01"].iloc[0] == pytest.approx(6 * 101.0 / SCADA_RATED_KWH["vestas"])
  assert hourly["unison_wtg01"].iloc[0] == pytest.approx(6 * 201.0 / SCADA_RATED_KWH["unison"])


def testScadaKeepsNegativesAndMasksSpikes():
  """음수는 정상 소전력 소비다 — 지우면 저풍속 감독 신호를 5분의 1 잃는다."""
  vestas, unison = makeScadaFrames(hours=2, spike=True, negative=True)
  hourly = load_scada_hourly(vestas, unison)
  expected = (5 * 101.0 + (-7.0)) / SCADA_RATED_KWH["vestas"]
  assert hourly["vestas_wtg01"].iloc[0] == pytest.approx(expected)
  # 스파이크가 있던 시간은 6슬롯을 못 채워 결측이 되고, 다음 시간은 살아 있다.
  assert np.isnan(hourly["vestas_wtg02"].iloc[0])
  assert not np.isnan(hourly["vestas_wtg02"].iloc[1])
  assert SCADA_SPIKE_LIMIT == 10_000.0


def testPartialHoursAreMaskedRatherThanSummedShort():
  vestas, unison = makeScadaFrames(hours=2, dropSlot=True, negative=False)
  hourly = load_scada_hourly(vestas, unison)
  assert np.isnan(hourly["unison_wtg03"].iloc[0])
  assert not np.isnan(hourly["unison_wtg01"].iloc[0])


def testGroupEnergyIsNaNWhenAnyMemberTurbineIsMissing():
  vestas, unison = makeScadaFrames(hours=2, dropSlot=True, negative=False)
  energy = scada_group_energy(load_scada_hourly(vestas, unison))
  assert np.isnan(energy["kpx_group_3"].iloc[0])
  assert not np.isnan(energy["kpx_group_1"].iloc[0])
  # G1은 vestas 01~06 여섯 기의 합이다.
  assert energy["kpx_group_1"].iloc[0] == pytest.approx(6 * sum(101.0 + n for n in range(6)))


def testScadaScaleRatioIsOneWhenLabelsEqualTheAggregate():
  vestas, unison = makeScadaFrames(hours=3, negative=False)
  hourly = load_scada_hourly(vestas, unison)
  energy = scada_group_energy(hourly)
  labels = energy.reset_index().rename(columns={"kst_dtm": "kst_dtm"})
  ratios = scada_scale_ratios(hourly, labels)
  assert set(ratios) == set(TARGET_COLS)
  for value in ratios.values():
    assert value == pytest.approx(1.0)
  table = assert_scada_scale(ratios, registered={column: 1.0 for column in TARGET_COLS})
  assert list(table.index) == TARGET_COLS


def testScadaScaleGateStopsOutsideTheRegisteredBand():
  with pytest.raises(RuntimeError, match="게이트 ③"):
    assert_scada_scale({"kpx_group_1": 6.02}, registered={"kpx_group_1": 1.0})


# --------------------------------------------------------------------------------------
# 단위·손실 건전성 게이트 (① · ⑥)
# --------------------------------------------------------------------------------------


def testUtilisationGateCatchesADoubleDivisionByCapacity():
  """M12 첫 실행의 사고 — 이미 정규화인 예측을 설비용량으로 한 번 더 나눴다."""
  healthy = pd.DataFrame(
    {column: np.full(50, 0.4 * CAPACITY_KWH[column]) for column in TARGET_COLS}
  )
  assert_utilisation(healthy, label="정상")
  collapsed = healthy / CAPACITY_KWH["kpx_group_1"]
  with pytest.raises(RuntimeError, match="게이트 ①"):
    assert_utilisation(collapsed, label="붕괴")


def testUtilisationGateSkipsChannelsThatNeverReceivedGradient():
  """학습 라벨이 0행인 그룹의 **출력 채널**은 검사 대상이 아니다.

  그룹이 행 복제가 아니라 출력 채널인 구조에서 `W_2022`의 Group 3은 기울기를 한 번도
  받지 못한다. 그 채널의 예측은 의미가 없고 동시에 어느 fold에서도 채점되지 않는다
  (F7의 채점 그룹은 G1·G2뿐이다). 검사에 넣으면 게이트가 **거짓 양성**을 낸다.
  """
  frame = pd.DataFrame({
    "kpx_group_1": np.full(20, 0.4 * CAPACITY_KWH["kpx_group_1"]),
    "kpx_group_2": np.full(20, 0.4 * CAPACITY_KWH["kpx_group_2"]),
    "kpx_group_3": np.zeros(20),
  })
  with pytest.raises(RuntimeError, match="게이트 ①"):
    assert_utilisation(frame, label="전 그룹")

  table = assert_utilisation(frame, columns=["kpx_group_1", "kpx_group_2"], label="학습 그룹만")
  assert list(table["그룹"]) == ["kpx_group_1", "kpx_group_2"]

  # 목록이 비면 조용히 통과하지 않는다 — 게이트를 무력화하는 가장 쉬운 길이다.
  with pytest.raises(RuntimeError, match="검사할 그룹"):
    assert_utilisation(frame, columns=[], label="빈 목록")


def testLossHealthGateComparesGroupCountAgainstTheWindow():
  features, labels, predict = makeTinyProblem(missingGroup=2)
  run = train_arm(
    "N1",
    window="W_TEST",
    train_features=features,
    train_labels=labels,
    predict_features=predict,
    epochs=3,
  )
  assert assert_loss_health(run, expected_groups=2, label="W_TEST")["그룹"] == 2
  with pytest.raises(RuntimeError, match="게이트 ⑥"):
    assert_loss_health(run, expected_groups=3, label="W_TEST")


# --------------------------------------------------------------------------------------
# 학습 — 재현과 형상
# --------------------------------------------------------------------------------------


def makeTinyProblem(*, blocks=12, predictBlocks=4, features=8, seed=0, missingGroup=None):
  generator = np.random.default_rng(seed)
  train = generator.normal(size=(blocks, BLOCK_HOURS, features)).astype("float32")
  predict = generator.normal(size=(predictBlocks, BLOCK_HOURS, features)).astype("float32")
  labels = generator.uniform(0.15, 0.9, size=(blocks, BLOCK_HOURS, 3)).astype("float32")
  if missingGroup is not None:
    labels[:, :, missingGroup] = np.nan
  return train, labels, predict


def testStandardisationFitsOnTheTrainingTensorOnly():
  """검증 구간 값으로 fit하는 것은 설계서 06 2.2·5.5절의 절대 금지다."""
  train, _, predict = makeTinyProblem()
  standardisedTrain, standardisedPredict = standardise(train, predict)
  flat = standardisedTrain.reshape(-1, train.shape[-1])
  assert np.allclose(flat.mean(axis=0), 0.0, atol=1e-5)
  assert np.allclose(flat.std(axis=0), 1.0, atol=1e-4)
  # 예측 텐서를 바꿔도 학습 텐서의 표준화 결과는 한 비트도 안 움직인다.
  again, _ = standardise(train, predict * 7.0 + 3.0)
  assert np.array_equal(standardisedTrain, again)
  assert not np.allclose(standardisedPredict.mean(axis=(0, 1)), 0.0, atol=1e-6)


def testConstantColumnsSurviveStandardisation():
  """imputer가 채운 빈 피처는 표준편차가 0이다 — 나누면 전 망이 `NaN`이 된다."""
  train = np.zeros((3, BLOCK_HOURS, 2), dtype="float32")
  train[:, :, 1] = 5.0
  standardised, = standardise(train)
  assert np.isfinite(standardised).all()


@pytest.mark.parametrize("arm", TRAINED_ARMS)
def testTrainingIsBitIdenticalUnderTheSameSeedAndThreadCount(arm):
  """조건 A ㉯가 성립할 수 있는 체제인지 — 로컬 CPU는 `ε_repro = 0`이 도달 가능하다."""
  train, labels, predict = makeTinyProblem(seed=4)
  scada = np.random.default_rng(9).uniform(
    0.0, 1.0, size=(train.shape[0], BLOCK_HOURS, SCADA_CHANNELS)
  ).astype("float32")
  keywords = {
    "window": "W_TEST",
    "train_features": train,
    "train_labels": labels,
    "predict_features": predict,
    "scada": scada if ARM_SPECS[arm].aux_outputs else None,
    "alphas": ALPHAS if ARM_SPECS[arm].loss == "pinball" else None,
    "epochs": 6,
    "keep_model": False,
  }
  first = train_arm(arm, **keywords)
  second = train_arm(arm, **keywords)
  assert np.array_equal(first.predictions, second.predictions)
  assert first.shared_hash == second.shared_hash
  assert first.predictions.shape == (predict.shape[0], BLOCK_HOURS, ARM_SPECS[arm].main_outputs)


def testLossKeepsGradientForPredictionsOutsideTheUnitInterval():
  """**`clamp`를 손실 안에 두면 구간 밖 출력 채널이 영구히 죽는다.**

  40에폭 대역 dry run에서 `W_2022_2023H1`의 N2가 Group 3 평균 이용률 정확히
  `0.000000`으로 잡혔다 — 그 채널이 전 행에서 음수로 내려간 뒤 `clamp`의 기울기 0이
  돌아올 경로를 막았다. clip은 **최종 출력에만** 걸고 손실은 원 출력에서 낸다.
  이 검사가 그 회귀를 막는다.
  """
  actual = np.full((40, 3), 0.5)
  index = scored_index(actual)
  predicted = torch.full((40, 3), -0.5, dtype=torch.float64, requires_grad=True)
  soft_total_loss(predicted, torch.tensor(actual), index).backward()

  gradient = predicted.grad
  assert gradient is not None
  # 세 채널 **전부**가 기울기를 받아야 한다 — 하나라도 0이면 그 채널은 죽은 것이다.
  assert (gradient.abs().sum(axis=0) > 0).all()
  # 기울기는 `y` 쪽(위)을 가리켜야 한다: 손실을 줄이려면 예측이 올라가야 한다.
  assert (gradient < 0).all()


def testPointArmsClipTheirOutputToTheUnitInterval():
  train, labels, predict = makeTinyProblem(seed=6)
  run = train_arm(
    "N1",
    window="W_TEST",
    train_features=train,
    train_labels=labels,
    predict_features=predict,
    epochs=4,
    keep_model=False,
  )
  assert run.predictions.min() >= 0.0
  assert run.predictions.max() <= 1.0


def testAuxArmRecordsItsContributionRatioEveryEpoch():
  """표⑩ — 예상 8이 "SCADA 무효"와 "`λ` 미달"을 가르는 데 쓴다."""
  train, labels, predict = makeTinyProblem(seed=7)
  scada = np.random.default_rng(2).uniform(
    0.0, 1.0, size=(train.shape[0], BLOCK_HOURS, SCADA_CHANNELS)
  ).astype("float32")
  run = train_arm(
    "N2",
    window="W_TEST",
    train_features=train,
    train_labels=labels,
    predict_features=predict,
    scada=scada,
    epochs=5,
  )
  assert run.history["λ·L_aux"].notna().all()
  assert (run.history["기여 지분"].between(0.0, 1.0)).all()
  # `λ·L_aux`는 보조 손실에 사전 등록 가중을 곱한 값이다.
  assert (run.history["λ·L_aux"] >= 0.0).all()


def testAuxArmWithoutScadaIsRefusedBeforeTraining():
  train, labels, predict = makeTinyProblem(seed=8)
  with pytest.raises(ValueError, match="SCADA"):
    train_arm(
      "N2",
      window="W_TEST",
      train_features=train,
      train_labels=labels,
      predict_features=predict,
      epochs=2,
    )


def testQuantileArmWithoutAlphasIsRefusedBeforeTraining():
  train, labels, predict = makeTinyProblem(seed=10)
  with pytest.raises(ValueError, match="분위 격자"):
    train_arm(
      "D2",
      window="W_TEST",
      train_features=train,
      train_labels=labels,
      predict_features=predict,
      epochs=2,
    )
