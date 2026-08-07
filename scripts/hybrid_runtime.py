"""같은 노트북이 로컬과 Colab 양쪽에서 돌게 하는 환경 부트스트랩.

노트북 17·19의 0번·3번 셀이 각자 들고 있던 세 가지 — 런타임 감지, 프로젝트 경로 해석,
버전 핀 점검 — 를 한곳으로 모은 모듈이다. 노트북마다 복사되던 코드가 갈라지면 재현
게이트의 기준도 같이 갈라지므로, 판정 로직은 하나만 둔다.

**설계 원칙 둘.**

1. **가드를 막다른 길로 만들지 않는다.** 노트북 17이 Colab에서 `RuntimeError`만 내고
   대안을 주지 않아 사용자의 실행이 한 번 죽은 적이 있다. 조건이 안 맞으면 `ok=False`와
   함께 **무엇을 하면 되는지**를 `actions`에 담아 돌려준다. 예외는 손쓸 방법이 없을
   때만 던진다(프로젝트 루트를 못 찾는 경우).
2. **설치된 버전이 아니라 import되는 버전으로 판정한다.** `importlib.metadata`는
   `dist-info`가 중복되면 거짓을 말한다 — 실제로 로컬에서 pandas·sklearn이 각각
   `None`·`1.5.1`로 잘못 보고된 적이 있다. 수치 재현을 좌우하는 것은 metadata가 아니라
   인터프리터가 실제로 로드하는 모듈이다.

사용 예 (노트북 첫 셀):

    import sys; sys.path.insert(0, "scripts")
    from hybrid_runtime import bootstrap

    env = bootstrap()
    for line in env["report"]:
      print(line)
    if not env["ok"]:
      raise RuntimeError("환경이 준비되지 않았습니다 — 위 안내를 따르세요")
"""

from __future__ import annotations

from pathlib import Path
import sys


# 노트북 16·17·19가 실제로 돈 환경이다. `requirements-ci.txt`의 핀(pandas 2.2.2·
# scikit-learn 1.5.1)과 갈려 있는데, 재현 게이트는 이쪽 실측값을 기준으로 걸려 있다.
# 둘을 맞추는 것은 남은 숙제이고, 이 모듈은 재현이 목적이므로 실측 쪽을 따른다.
#
# **`catboost`는 M5(설계서 10 9.1절)가 추가했다.** `cat_pooled`가 앙상블 구성원이 된
# 순간부터 CatBoost 버전이 수치를 좌우하는데, 이 목록에 없으면 버전이 바뀌어도 재현
# 게이트가 **예외 없이 조용히** 통과했다. `requirements-ci.txt`에는 여전히 없고
# (CI는 노트북을 실행하지 않는다) 로컬에서 `pip install catboost==1.2.10`으로 넣는다 —
# 그 환경에서 `bootstrap()`은 `ok=False`와 함께 그 설치 명령을 안내한다.
DEFAULT_PINS = {
  "numpy": "1.26.4",
  "pandas": "3.0.3",
  "scikit-learn": "1.9.0",
  "lightgbm": "4.7.0",
  "catboost": "1.2.10",
}

# 배포판 이름과 import 이름이 다른 것들. 판정은 오른쪽(import 이름)으로 한다.
MODULE_OF = {
  "numpy": "numpy",
  "pandas": "pandas",
  "scikit-learn": "sklearn",
  "lightgbm": "lightgbm",
  "catboost": "catboost",
  "pyarrow": "pyarrow",
}

# Colab으로 반출한 파생 피처가 놓이는 자리. 원자료(data/raw/open)는 여기 오지 않는다.
COLAB_DATA_SUBPATH = ("data", "interim", "colab")
LOCAL_DATA_SUBPATH = ("data", "raw", "open")

# 로컬 원자료 디렉터리를 식별하는 표지 파일. 노트북 19의 판정과 같은 파일을 쓴다.
LOCAL_DATA_MARKER = ("train", "train_labels.csv")


def detectRuntime():
  """`"colab"` 또는 `"local"`. `google.colab` import 성공 여부로만 가른다."""
  try:
    import google.colab  # noqa: F401
  except ImportError:
    return "local"
  return "colab"


def resolveProjectRoot(start=None):
  """`src/baram`을 가진 가장 가까운 조상 디렉터리.

  노트북이 `notebooks/`에서 실행되든 저장소 루트에서 실행되든 같은 곳을 가리키게 한다.
  """
  here = Path(start).resolve() if start is not None else Path.cwd().resolve()
  for candidate in [here, *here.parents]:
    if (candidate / "src" / "baram").is_dir():
      return candidate
  raise RuntimeError(
    f"src/baram을 찾지 못했습니다 (탐색 시작: {here}). "
    "저장소 안에서 실행하고 있는지 확인하세요"
  )


def resolveDataDir(projectRoot, runtime=None):
  """런타임에 맞는 데이터 디렉터리. 없으면 `None`을 준다 — 판단은 호출 측이 한다.

  로컬은 공식 원자료를, Colab은 반출된 파생 피처를 본다. Colab에서 원자료를 찾지
  않는 것이 핵심이다 — 애초에 그쪽으로 올리지 않기 때문이다.
  """
  projectRoot = Path(projectRoot)
  runtime = runtime or detectRuntime()

  if runtime == "colab":
    colabDir = projectRoot.joinpath(*COLAB_DATA_SUBPATH)
    return colabDir if colabDir.is_dir() else None

  # 로컬 원자료는 저장소 밖에 있을 수도 있어 조상까지 거슬러 본다.
  for candidate in [projectRoot, *projectRoot.parents]:
    dataDir = candidate.joinpath(*LOCAL_DATA_SUBPATH)
    if dataDir.joinpath(*LOCAL_DATA_MARKER).is_file():
      return dataDir
  return None


def loadedVersion(moduleName):
  """실제로 import되는 버전. 결과를 좌우하는 것은 dist metadata가 아니라 이쪽이다."""
  try:
    module = __import__(moduleName)
  except Exception as error:
    return f"import 실패 ({type(error).__name__})"
  return getattr(module, "__version__", None)


def verifyPins(pins=None):
  """핀별 `{expected, actual, ok}`. 어긋난 것이 하나라도 있으면 재현 게이트가 깨진다."""
  pins = DEFAULT_PINS if pins is None else pins
  result = {}
  for distribution, expected in pins.items():
    actual = loadedVersion(MODULE_OF.get(distribution, distribution))
    result[distribution] = {
      "expected": expected,
      "actual": actual,
      "ok": actual == expected,
    }
  return result


def pinInstallCommand(pinStatus):
  """어긋난 핀만 모아 만든 설치 명령. 전부 맞으면 `None`."""
  drifted = [name for name, state in pinStatus.items() if not state["ok"]]
  if not drifted:
    return None
  specs = " ".join(f"{name}=={pinStatus[name]['expected']}" for name in drifted)
  return f"pip install -q {specs}"


def bootstrap(pins=None, start=None, insertSrcPath=True):
  """런타임 감지 → 경로 해석 → 핀 점검을 묶어 실행 가능 여부를 판정한다.

  Returns:
    dict: `runtime` `projectRoot` `dataDir` `pins` `ok` `actions` `report`.
      `ok`가 False면 `actions`에 담긴 안내를 사람이 수행해야 한다.
  """
  runtime = detectRuntime()
  projectRoot = resolveProjectRoot(start)
  dataDir = resolveDataDir(projectRoot, runtime=runtime)
  pinStatus = verifyPins(pins)

  actions = []

  if insertSrcPath:
    srcPath = str(projectRoot / "src")
    if srcPath not in sys.path:
      sys.path.insert(0, srcPath)

  installCommand = pinInstallCommand(pinStatus)
  if installCommand:
    actions.append(f"버전 핀이 어긋났습니다 — `{installCommand}` 실행")
    if runtime == "colab":
      # numpy는 Colab이 미리 로드해 두므로 버전을 바꾸면 재시작 없이는 반영되지 않는다.
      actions.append("설치 후 런타임을 재시작하세요 (numpy가 미리 로드돼 있습니다)")

  if dataDir is None:
    if runtime == "colab":
      actions.append(
        "파생 피처가 없습니다 — 로컬에서 "
        "`python scripts/export_features_for_colab.py --feature-set <이름>`으로 만든 뒤 "
        f"`{'/'.join(COLAB_DATA_SUBPATH)}`에 올리세요 (원자료는 올리지 않습니다)"
      )
    else:
      actions.append(
        f"공식 원자료를 찾지 못했습니다 — `{'/'.join(LOCAL_DATA_SUBPATH)}/"
        f"{'/'.join(LOCAL_DATA_MARKER)}`가 있는지 확인하세요"
      )

  report = [
    f"런타임      : {runtime}",
    f"프로젝트 루트 : {projectRoot}",
    f"데이터 경로  : {dataDir if dataDir is not None else '(없음)'}",
  ]
  for name, state in pinStatus.items():
    mark = "OK" if state["ok"] else "!!"
    report.append(f"  [{mark}] {name:<13} 기대 {state['expected']:<8} 실제 {state['actual']}")
  report.extend(f"  -> {action}" for action in actions)

  return {
    "runtime": runtime,
    "projectRoot": projectRoot,
    "dataDir": dataDir,
    "pins": pinStatus,
    "ok": not actions,
    "actions": actions,
    "report": report,
  }


def main():
  environment = bootstrap()
  for line in environment["report"]:
    print(line)
  return 0 if environment["ok"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
