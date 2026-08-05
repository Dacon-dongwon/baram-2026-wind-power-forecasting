import numpy as np
import pandas as pd
import pytest

from baram.features.physics import (
  DEFAULT_ALPHA_CLIP,
  DEFAULT_SOURCE_SPREAD_SPECS,
  DRY_AIR_GAS_CONSTANT,
  HUB_HEIGHT_M,
  ScalarSpreadSpec,
  derive_physics_features,
  derive_source_spread,
  source_spread_feature_names,
)
from baram.features.wind_vector import DEFAULT_CALM_SPEED_THRESHOLD


def makePhysicsFrame(source="ldaps", rows=4):
  """물리 파생 입력 계약을 만족하는 최소 frame."""
  frame = pd.DataFrame(
    {
      "forecast_kst_dtm": pd.to_datetime(["2024-01-01 01:00"] * rows),
      "grid_id": [f"g{index}" for index in range(rows)],
      "windvec_10m_speed": [4.0, 2.0, 5.0, 1.0][:rows],
      "surface_0_sp": [90000.0, 90500.0, 91000.0, 89500.0][:rows],
    }
  )
  if source == "ldaps":
    # 중점 (max+min)/2가 U=4·V=3이 되도록 두어 hypot이 정확히 5가 된다.
    frame["heightAboveGround_50_50MUmax"] = [5.0, 3.0, 7.0, 2.0][:rows]
    frame["heightAboveGround_50_50MUmin"] = [3.0, 1.0, 5.0, 0.0][:rows]
    frame["heightAboveGround_50_50MVmax"] = [4.0, 2.0, 6.0, 1.0][:rows]
    frame["heightAboveGround_50_50MVmin"] = [2.0, 0.0, 4.0, -1.0][:rows]
    frame["heightAboveGround_2_t"] = [280.0, 281.0, 279.0, 282.0][:rows]
    frame["heightAboveGround_2_q"] = [0.0, 0.005, 0.007, 0.004][:rows]
  else:
    frame["windvec_100m_speed"] = [8.0, 4.0, 10.0, 2.0][:rows]
    frame["heightAboveGround_2_2t"] = [283.0, 284.0, 282.0, 285.0][:rows]
    frame["heightAboveGround_2_2sh"] = [0.0, 0.005, 0.007, 0.004][:rows]
  return frame


def makeAggregatedFrame(rows=3):
  """source spread 입력 계약을 만족하는 최소 집계 frame."""
  return pd.DataFrame(
    {
      "forecast_kst_dtm": pd.to_datetime(
        ["2024-01-01 01:00", "2024-01-01 02:00", "2024-01-01 03:00"][:rows]
      ),
      "ldaps_windvec_10m_speed_mean": [5.0, 4.0, 3.0][:rows],
      "ldaps_windvec_10m_from_sin_mean": [0.0, 1.0, 0.0][:rows],
      "ldaps_windvec_10m_from_cos_mean": [1.0, 0.0, 0.5][:rows],
      "ldaps_heightAboveGround_2_t_mean": [281.0, 282.0, 280.0][:rows],
      "ldaps_heightAboveGround_2_q_mean": [0.007, 0.006, 0.008][:rows],
      "ldaps_meanSea_0_prmsl_mean": [102000.0, 101800.0, 102200.0][:rows],
      "ldaps_etc_0_lcc_mean": [0.5, 0.2, 0.9][:rows],
      "ldaps_etc_0_mcc_mean": [0.4, 0.1, 0.8][:rows],
      "ldaps_etc_0_hcc_mean": [0.3, 0.0, 0.7][:rows],
      "gfs_windvec_10m_speed_mean": [2.0, 3.0, 1.0][:rows],
      "gfs_windvec_10m_from_sin_mean": [0.0, 0.0, 0.0][:rows],
      "gfs_windvec_10m_from_cos_mean": [-1.0, 1.0, 0.25][:rows],
      "gfs_heightAboveGround_2_2t_mean": [283.0, 284.0, 281.0][:rows],
      "gfs_heightAboveGround_2_2sh_mean": [0.008, 0.005, 0.009][:rows],
      "gfs_meanSea_0_prmsl_mean": [102181.0, 101900.0, 102300.0][:rows],
      "gfs_lowCloudLayer_0_lcc_mean": [0.1, 0.2, 0.3][:rows],
      "gfs_middleCloudLayer_0_mcc_mean": [0.2, 0.3, 0.4][:rows],
      "gfs_highCloudLayer_0_hcc_mean": [0.3, 0.4, 0.5][:rows],
    }
  )


class TestShearAndHubHeight:
  def test_ldaps_50m_풍속은_max_min_중점의_크기다(self):
    result = derive_physics_features(makePhysicsFrame(), source="ldaps", density=False)

    # U 중점 (5+3)/2 = 4, V 중점 (4+2)/2 = 3 → hypot = 5
    assert result.loc[0, "phys_50m_speed"] == pytest.approx(5.0)

  def test_전단지수는_두_높이_풍속비의_로그다(self):
    frame = makePhysicsFrame()
    result = derive_physics_features(frame, source="ldaps", density=False)

    speed50 = result["phys_50m_speed"].to_numpy(dtype=float)
    speed10 = frame["windvec_10m_speed"].to_numpy(dtype=float)
    expected = np.log(speed50 / speed10) / np.log(5.0)
    assert result["phys_alpha_10_50"].to_numpy() == pytest.approx(expected)

  def test_gfs_전단지수는_ln10을_나눈다(self):
    frame = makePhysicsFrame("gfs")
    result = derive_physics_features(frame, source="gfs", density=False)

    expected = np.log(
      frame["windvec_100m_speed"].to_numpy(dtype=float)
      / frame["windvec_10m_speed"].to_numpy(dtype=float)
    ) / np.log(10.0)
    assert result["phys_alpha_10_100"].to_numpy() == pytest.approx(expected)

  def test_hub_풍속은_clip한_지수로만_외삽한다(self):
    frame = makePhysicsFrame()
    # v50/v10 = 5/4 → alpha = ln(1.25)/ln 5 ≈ 0.1386으로 clip 안쪽,
    # 3행은 v10 = 1이라 alpha = ln(5)/ln 5 = 1.0으로 상한을 넘는다.
    frame.loc[3, "windvec_10m_speed"] = 1.0
    frame.loc[3, ["heightAboveGround_50_50MUmax", "heightAboveGround_50_50MUmin"]] = [5.0, 3.0]
    frame.loc[3, ["heightAboveGround_50_50MVmax", "heightAboveGround_50_50MVmin"]] = [4.0, 2.0]

    result = derive_physics_features(frame, source="ldaps", density=False)

    assert result.loc[3, "phys_alpha_10_50"] == pytest.approx(1.0)
    assert result.loc[3, "phys_speed_117"] == pytest.approx(
      5.0 * (HUB_HEIGHT_M / 50.0) ** DEFAULT_ALPHA_CLIP[1]
    )

  def test_alpha는_clip하지_않은_값을_노출한다(self):
    frame = makePhysicsFrame()
    frame.loc[0, "windvec_10m_speed"] = 1.0

    result = derive_physics_features(frame, source="ldaps", density=False)

    assert result.loc[0, "phys_alpha_10_50"] > DEFAULT_ALPHA_CLIP[1]

  def test_정온이면_alpha와_hub_풍속만_결측이_된다(self):
    frame = makePhysicsFrame()
    frame.loc[0, "windvec_10m_speed"] = 0.0

    result = derive_physics_features(frame, source="ldaps", density=False)

    assert np.isnan(result.loc[0, "phys_alpha_10_50"])
    assert np.isnan(result.loc[0, "phys_speed_117"])
    assert result.loc[0, "phys_50m_speed"] == pytest.approx(5.0)

  def test_calm_문턱은_wind_vector와_같은_값이다(self):
    frame = makePhysicsFrame()
    frame.loc[0, "windvec_10m_speed"] = DEFAULT_CALM_SPEED_THRESHOLD

    result = derive_physics_features(frame, source="ldaps", density=False)

    assert np.isnan(result.loc[0, "phys_alpha_10_50"])

  def test_gfs는_100m_풍속을_노출하지_않는다(self):
    result = derive_physics_features(makePhysicsFrame("gfs"), source="gfs")
    derived = [name for name in result.columns if name.startswith("phys_")]

    assert derived == ["phys_alpha_10_100", "phys_speed_117", "phys_rho", "phys_wpd_100"]


class TestMaxMinContract:
  def test_위반_행은_50m_풍속과_풍력밀도가_결측이_된다(self):
    frame = makePhysicsFrame()
    frame.loc[1, "heightAboveGround_50_50MUmax"] = 0.0
    frame.loc[1, "heightAboveGround_50_50MUmin"] = 1.0

    result = derive_physics_features(frame, source="ldaps")

    assert np.isnan(result.loc[1, "phys_50m_speed"])
    assert np.isnan(result.loc[1, "phys_alpha_10_50"])
    assert np.isnan(result.loc[1, "phys_wpd_50"])
    assert result.loc[0, "phys_50m_speed"] == pytest.approx(5.0)

  def test_V_성분_위반도_같이_잡는다(self):
    frame = makePhysicsFrame()
    frame.loc[2, "heightAboveGround_50_50MVmax"] = -1.0

    result = derive_physics_features(frame, source="ldaps", density=False)

    assert np.isnan(result.loc[2, "phys_50m_speed"])

  def test_값을_고쳐_쓰지_않는다(self):
    frame = makePhysicsFrame()
    frame.loc[1, "heightAboveGround_50_50MUmax"] = 0.0
    frame.loc[1, "heightAboveGround_50_50MUmin"] = 1.0
    before = frame.copy(deep=True)

    derive_physics_features(frame, source="ldaps")

    pd.testing.assert_frame_equal(frame, before)


class TestDensityAndWindPowerDensity:
  def test_건조공기에서는_기체상태방정식_그대로다(self):
    frame = makePhysicsFrame()
    result = derive_physics_features(frame, source="ldaps", shear=False)

    assert result.loc[0, "phys_rho"] == pytest.approx(
      90000.0 / (DRY_AIR_GAS_CONSTANT * 280.0)
    )

  def test_습도는_가온도로_들어간다(self):
    frame = makePhysicsFrame()
    result = derive_physics_features(frame, source="ldaps", shear=False)

    assert result.loc[1, "phys_rho"] == pytest.approx(
      90500.0 / (DRY_AIR_GAS_CONSTANT * 281.0 * (1.0 + 0.608 * 0.005))
    )

  def test_풍력밀도는_밀도와_상위높이_풍속의_세제곱_곱이다(self):
    frame = makePhysicsFrame()
    result = derive_physics_features(frame, source="ldaps", shear=False)

    density = 90000.0 / (DRY_AIR_GAS_CONSTANT * 280.0)
    assert result.loc[0, "phys_wpd_50"] == pytest.approx(0.5 * density * 5.0**3)

  def test_gfs는_100m_풍속으로_풍력밀도를_만든다(self):
    frame = makePhysicsFrame("gfs")
    result = derive_physics_features(frame, source="gfs", shear=False)

    density = 90000.0 / (DRY_AIR_GAS_CONSTANT * 283.0)
    assert result.loc[0, "phys_wpd_100"] == pytest.approx(0.5 * density * 8.0**3)

  def test_밀도만_켜면_50m_풍속을_노출하지_않는다(self):
    result = derive_physics_features(makePhysicsFrame(), source="ldaps", shear=False)
    derived = [name for name in result.columns if name.startswith("phys_")]

    assert derived == ["phys_rho", "phys_wpd_50"]

  def test_세제곱_단독_컬럼은_만들지_않는다(self):
    """v³은 단조 변환이라 트리에 정확히 0을 더한다(설계서 08 1.1절)."""
    result = derive_physics_features(makePhysicsFrame(), source="ldaps")
    derived = [name for name in result.columns if name.startswith("phys_")]

    assert derived == [
      "phys_50m_speed",
      "phys_alpha_10_50",
      "phys_speed_117",
      "phys_rho",
      "phys_wpd_50",
    ]


class TestMissingValuePolicy:
  def test_입력_결측은_파생으로_전파되고_메우지_않는다(self):
    frame = makePhysicsFrame()
    frame.loc[0, "heightAboveGround_2_t"] = np.nan
    frame.loc[1, "windvec_10m_speed"] = np.nan

    result = derive_physics_features(frame, source="ldaps")

    assert np.isnan(result.loc[0, "phys_rho"])
    assert np.isnan(result.loc[0, "phys_wpd_50"])
    assert np.isnan(result.loc[1, "phys_alpha_10_50"])
    assert result.loc[1, "phys_rho"] == pytest.approx(
      90500.0 / (DRY_AIR_GAS_CONSTANT * 281.0 * (1.0 + 0.608 * 0.005))
    )

  def test_결측을_상수로_채우지_않는다(self):
    frame = makePhysicsFrame()
    frame["windvec_10m_speed"] = np.nan

    result = derive_physics_features(frame, source="ldaps", density=False)

    assert result["phys_alpha_10_50"].isna().all()
    assert result["phys_speed_117"].isna().all()


class TestGuards:
  def test_wind_vector_뒤에_불러야_한다(self):
    """설계서 08 8.3절 — windvec_* 풍속이 없으면 호출 순서가 틀린 것이다."""
    frame = makePhysicsFrame().drop(columns=["windvec_10m_speed"])

    with pytest.raises(ValueError, match="누락.*windvec_10m_speed"):
      derive_physics_features(frame, source="ldaps", density=False)

  def test_이름_충돌은_닫힌_실패다(self):
    frame = makePhysicsFrame()
    frame["phys_rho"] = 1.0

    with pytest.raises(ValueError, match="파생 feature 이름 충돌.*phys_rho"):
      derive_physics_features(frame, source="ldaps")

  @pytest.mark.parametrize("badValue", ["문자", True, 1 + 2j])
  def test_실수형이_아닌_입력을_거부한다(self, badValue):
    frame = makePhysicsFrame()
    frame["heightAboveGround_2_t"] = badValue

    with pytest.raises(ValueError, match="실수형이 아닌"):
      derive_physics_features(frame, source="ldaps", shear=False)

  def test_무한값을_거부한다(self):
    frame = makePhysicsFrame()
    frame.loc[0, "surface_0_sp"] = np.inf

    with pytest.raises(ValueError, match="무한값"):
      derive_physics_features(frame, source="ldaps", shear=False)

  def test_중복_컬럼을_거부한다(self):
    frame = makePhysicsFrame()
    duplicated = pd.concat([frame, frame[["surface_0_sp"]]], axis=1)

    with pytest.raises(ValueError, match="중복 컬럼"):
      derive_physics_features(duplicated, source="ldaps", shear=False)

  def test_지원하지_않는_source를_거부한다(self):
    with pytest.raises(ValueError, match="지원하지 않는 weather source"):
      derive_physics_features(makePhysicsFrame(), source="wrf")

  def test_두_블록을_모두_끄면_거부한다(self):
    with pytest.raises(ValueError, match="하나 이상"):
      derive_physics_features(makePhysicsFrame(), source="ldaps", shear=False, density=False)

  @pytest.mark.parametrize("badThreshold", [-1.0, np.nan, np.inf, True, "0.1"])
  def test_잘못된_calm_문턱을_거부한다(self, badThreshold):
    with pytest.raises(ValueError, match="calm_speed_threshold"):
      derive_physics_features(
        makePhysicsFrame(),
        source="ldaps",
        density=False,
        calm_speed_threshold=badThreshold,
      )

  @pytest.mark.parametrize("badClip", [(0.6, -0.3), (np.nan, 0.6), (0.1,)])
  def test_잘못된_alpha_clip을_거부한다(self, badClip):
    with pytest.raises(ValueError, match="alpha_clip"):
      derive_physics_features(
        makePhysicsFrame(),
        source="ldaps",
        density=False,
        alpha_clip=badClip,
      )

  def test_빈_frame을_거부한다(self):
    with pytest.raises(ValueError, match="비어 있을 수 없습니다"):
      derive_physics_features(makePhysicsFrame().iloc[:0], source="ldaps")


class TestPurity:
  def test_입력을_바꾸지_않고_새_컬럼은_뒤에_붙는다(self):
    frame = makePhysicsFrame()
    original = frame.copy(deep=True)

    result = derive_physics_features(frame, source="ldaps")

    pd.testing.assert_frame_equal(frame, original)
    assert list(result.columns) == [
      *original.columns,
      "phys_50m_speed",
      "phys_alpha_10_50",
      "phys_speed_117",
      "phys_rho",
      "phys_wpd_50",
    ]

  def test_같은_입력이면_같은_결과다(self):
    left = derive_physics_features(makePhysicsFrame(), source="ldaps")
    right = derive_physics_features(makePhysicsFrame(), source="ldaps")

    pd.testing.assert_frame_equal(left, right)


class TestSourceSpread:
  def test_설계서가_고정한_여덟_개를_이_순서로_만든다(self):
    assert source_spread_feature_names() == (
      "spread_speed_10m",
      "spread_dir_10m",
      "spread_t2m",
      "spread_q2m",
      "spread_prmsl",
      "spread_lcc",
      "spread_mcc",
      "spread_hcc",
    )

  def test_스칼라_spread는_ldaps에서_gfs를_뺀다(self):
    result = derive_source_spread(makeAggregatedFrame())

    assert result.loc[0, "spread_speed_10m"] == pytest.approx(3.0)
    assert result.loc[0, "spread_t2m"] == pytest.approx(-2.0)
    assert result.loc[0, "spread_prmsl"] == pytest.approx(-181.0)

  def test_풍향_spread는_원형거리다(self):
    result = derive_source_spread(makeAggregatedFrame())

    # 0행: 정반대 방향 → 1 - cos(pi) = 2, 1행: 직교 → 1
    assert result.loc[0, "spread_dir_10m"] == pytest.approx(2.0)
    assert result.loc[1, "spread_dir_10m"] == pytest.approx(1.0)

  def test_합성벡터_길이가_달라도_각도만_잰다(self):
    """격자 평균된 단위벡터는 길이가 1이 아니다. 정규화 없이는 각도가 아니다."""
    frame = makeAggregatedFrame()
    # 2행은 둘 다 정북(sin=0, cos>0)이고 길이만 0.5 vs 0.25다.
    result = derive_source_spread(frame)

    assert result.loc[2, "spread_dir_10m"] == pytest.approx(0.0)

  def test_합성길이가_0이면_방향이_정의되지_않는다(self):
    frame = makeAggregatedFrame()
    frame.loc[0, "ldaps_windvec_10m_from_sin_mean"] = 0.0
    frame.loc[0, "ldaps_windvec_10m_from_cos_mean"] = 0.0

    result = derive_source_spread(frame)

    assert np.isnan(result.loc[0, "spread_dir_10m"])
    assert result.loc[0, "spread_speed_10m"] == pytest.approx(3.0)

  def test_비습을_짝지어_상대습도를_피한다(self):
    """LDAPS 상대습도는 110.38%까지 가고 GFS는 100.00%에서 잘린다(설계서 08 2.5절)."""
    columns = {
      column
      for spec in DEFAULT_SOURCE_SPREAD_SPECS
      for column in spec.required_columns
    }

    assert "ldaps_heightAboveGround_2_q_mean" in columns
    assert "gfs_heightAboveGround_2_2sh_mean" in columns
    assert not any("_2_r_mean" in column or "_2_2r_mean" in column for column in columns)

  def test_지면기압과_단파복사는_짝짓지_않는다(self):
    columns = {
      column
      for spec in DEFAULT_SOURCE_SPREAD_SPECS
      for column in spec.required_columns
    }

    assert not any("surface_0_sp" in column for column in columns)
    assert not any("NDNSW" in column or "dswrf" in column for column in columns)

  def test_결측은_전파되고_메우지_않는다(self):
    frame = makeAggregatedFrame()
    frame.loc[1, "gfs_heightAboveGround_2_2t_mean"] = np.nan

    result = derive_source_spread(frame)

    assert np.isnan(result.loc[1, "spread_t2m"])
    assert not result["spread_t2m"].isna().all()

  def test_입력을_바꾸지_않고_새_컬럼은_뒤에_붙는다(self):
    frame = makeAggregatedFrame()
    original = frame.copy(deep=True)

    result = derive_source_spread(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert list(result.columns) == [*original.columns, *source_spread_feature_names()]

  def test_필수_집계_컬럼이_없으면_닫힌_실패다(self):
    frame = makeAggregatedFrame().drop(columns=["gfs_meanSea_0_prmsl_mean"])

    with pytest.raises(ValueError, match="누락.*gfs_meanSea_0_prmsl_mean"):
      derive_source_spread(frame)

  def test_이름_충돌은_닫힌_실패다(self):
    frame = makeAggregatedFrame()
    frame["spread_t2m"] = 0.0

    with pytest.raises(ValueError, match="파생 feature 이름 충돌.*spread_t2m"):
      derive_source_spread(frame)

  def test_커스텀_spec의_이름도_돌려준다(self):
    specs = (
      ScalarSpreadSpec(
        "spread_t2m",
        "ldaps_heightAboveGround_2_t_mean",
        "gfs_heightAboveGround_2_2t_mean",
      ),
    )
    result = derive_source_spread(makeAggregatedFrame(), specs=specs)

    assert source_spread_feature_names(specs) == ("spread_t2m",)
    assert [name for name in result.columns if name.startswith("spread_")] == ["spread_t2m"]

  def test_중복_이름_spec을_거부한다(self):
    spec = DEFAULT_SOURCE_SPREAD_SPECS[0]

    with pytest.raises(ValueError, match="중복 파생 feature 이름"):
      derive_source_spread(makeAggregatedFrame(), specs=(spec, spec))
