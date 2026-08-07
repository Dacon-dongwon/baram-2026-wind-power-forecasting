"""로컬·Colab 겸용 부트스트랩과 파생 피처 반출의 안전장치 검증.

**여기서 검증하는 것은 로컬에서 확인 가능한 계약뿐이다.** Colab 런타임 자체는 이
테스트에서 띄울 수 없으므로, Colab 분기는 `runtime="colab"`을 주입해 경로 해석만 본다.

가장 중요한 것은 마지막 묶음이다 — 반출물에 원자료 격자 컬럼이 섞이면 325MB를 로컬에
묶어두려던 전략 자체가 무너지므로, 화이트리스트 검사가 실제로 막는지를 본다.
"""

from pathlib import Path
import sys

import pandas as pd
import pytest


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
  sys.path.insert(0, str(SCRIPTS_DIR))

from export_features_for_colab import assertNoRawColumns  # noqa: E402
from export_features_for_colab import formatBytes  # noqa: E402
from hybrid_runtime import DEFAULT_PINS  # noqa: E402
from hybrid_runtime import bootstrap  # noqa: E402
from hybrid_runtime import detectRuntime  # noqa: E402
from hybrid_runtime import loadedVersion  # noqa: E402
from hybrid_runtime import pinInstallCommand  # noqa: E402
from hybrid_runtime import resolveDataDir  # noqa: E402
from hybrid_runtime import resolveProjectRoot  # noqa: E402
from hybrid_runtime import verifyPins  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_detectRuntime은_이_환경을_local로_판정한다():
  """테스트는 로컬에서만 돌므로 colab이 나오면 감지 로직이 깨진 것이다."""
  assert detectRuntime() == "local"


def test_resolveProjectRoot는_어느_하위에서_시작해도_같은_루트를_찾는다():
  assert resolveProjectRoot(PROJECT_ROOT / "tests") == PROJECT_ROOT
  assert resolveProjectRoot(PROJECT_ROOT / "src" / "baram") == PROJECT_ROOT


def test_resolveProjectRoot는_저장소_밖에서_안내와_함께_실패한다(tmp_path):
  with pytest.raises(RuntimeError, match="src/baram"):
    resolveProjectRoot(tmp_path)


def test_resolveDataDir는_colab에서_원자료가_아니라_반출_경로를_본다(tmp_path):
  """Colab 분기가 data/raw/open을 찾으면 안 된다 — 그쪽으로는 올리지 않기 때문이다."""
  raw = tmp_path / "data" / "raw" / "open" / "train"
  raw.mkdir(parents=True)
  (raw / "train_labels.csv").write_text("kst_dtm\n", encoding="utf-8")

  assert resolveDataDir(tmp_path, runtime="colab") is None

  colabDir = tmp_path / "data" / "interim" / "colab"
  colabDir.mkdir(parents=True)
  assert resolveDataDir(tmp_path, runtime="colab") == colabDir


def test_resolveDataDir는_로컬에서_표지_파일로_원자료를_식별한다(tmp_path):
  assert resolveDataDir(tmp_path, runtime="local") is None

  train = tmp_path / "data" / "raw" / "open" / "train"
  train.mkdir(parents=True)
  (train / "train_labels.csv").write_text("kst_dtm\n", encoding="utf-8")
  assert resolveDataDir(tmp_path, runtime="local") == tmp_path / "data" / "raw" / "open"


def test_verifyPins는_어긋난_핀을_잡아낸다():
  """핀 판정이 물러지면 재현 게이트가 예외 없이 조용히 깨진다."""
  installed = loadedVersion("pandas")
  status = verifyPins({"pandas": installed, "numpy": "0.0.0-존재하지-않는-버전"})

  assert status["pandas"]["ok"] is True
  assert status["numpy"]["ok"] is False
  assert status["numpy"]["expected"] == "0.0.0-존재하지-않는-버전"


def test_loadedVersion은_없는_모듈에_예외_대신_사유를_돌려준다():
  assert "import 실패" in loadedVersion("이런_모듈은_없다")


def test_pinInstallCommand는_어긋난_것만_모은다():
  status = verifyPins({"pandas": loadedVersion("pandas"), "lightgbm": "0.0.0"})
  command = pinInstallCommand(status)

  assert "lightgbm==0.0.0" in command
  assert "pandas" not in command

  assert pinInstallCommand(verifyPins({"pandas": loadedVersion("pandas")})) is None


def test_bootstrap은_핀이_어긋나면_막다른_길_대신_할_일을_준다():
  """노트북 17이 Colab에서 RuntimeError만 내고 죽은 전례가 있어 계약으로 고정한다."""
  environment = bootstrap(pins={"lightgbm": "0.0.0"})

  assert environment["ok"] is False
  assert environment["actions"], "무엇을 해야 하는지가 비어 있으면 안 된다"
  assert any("pip install" in action for action in environment["actions"])
  assert environment["runtime"] == "local"
  assert environment["projectRoot"] == PROJECT_ROOT


def test_bootstrap은_src를_import_경로에_넣는다():
  environment = bootstrap(pins={})
  assert str(environment["projectRoot"] / "src") in sys.path


def test_DEFAULT_PINS는_노트북_실측_환경을_가리킨다():
  """requirements-ci.txt가 아니라 노트북 16·17·19가 실제로 돈 환경이 기준이다."""
  assert DEFAULT_PINS["pandas"] == "3.0.3"
  assert DEFAULT_PINS["scikit-learn"] == "1.9.0"
  assert DEFAULT_PINS["lightgbm"] == "4.7.0"


def test_DEFAULT_PINS는_학습에_쓰는_모든_부스터를_덮는다():
  """**M5가 catboost를 넣었다**(설계서 10 9.1절).

  `cat_pooled`가 앙상블 구성원이 된 순간부터 CatBoost 버전이 수치를 좌우하는데,
  이 목록에 없으면 버전이 바뀌어도 재현 게이트가 예외 없이 조용히 통과했다.
  """
  assert DEFAULT_PINS["catboost"] == "1.2.10"
  assert set(DEFAULT_PINS) >= {"numpy", "pandas", "scikit-learn", "lightgbm", "catboost"}


def test_assertNoRawColumns는_격자_원본이_섞이면_막는다():
  """이 검사가 통과시키면 원자료가 Colab으로 딸려 나간다 — 전략의 마지막 문이다."""
  allowed = {"ldaps_ws_mean", "kpx_group_1"}
  clean = pd.DataFrame({"ldaps_ws_mean": [1.0], "kpx_group_1": [2.0]})
  assertNoRawColumns(clean, allowed, "train")

  leaked = clean.assign(**{"ldaps_ws_lat37.5_lon126.9": [3.0]})
  with pytest.raises(RuntimeError, match="허용되지 않은 컬럼"):
    assertNoRawColumns(leaked, allowed, "train")


def test_formatBytes는_사람이_읽는_단위로_바꾼다():
  assert formatBytes(512).endswith("B")
  assert "MB" in formatBytes(5 * 1024 * 1024)
  assert "GB" in formatBytes(3 * 1024**3)
