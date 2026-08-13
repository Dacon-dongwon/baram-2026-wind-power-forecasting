"""발표 HTML을 PDF로 내보낸다 (2차 제출물 · 설계서 04 8절 · 11절).

`reports/presentation/BARAM-2026-presentation.html`을 1280×720 슬라이드 21장짜리
PDF로 굽는다. PDF는 git에 커밋하지 않는다(바이너리이고 매번 통째로 바뀐다) —
**정본은 HTML이고 이 스크립트가 재현 경로다.**

실행:
  python scripts/export_presentation_pdf.py
  python scripts/export_presentation_pdf.py --output 어디에/둘지.pdf

필요한 것:
  playwright + 로컬 Chrome. `requirements-ci.txt`에는 없다 — 발표 산출물 전용이고
  테스트·CI 경로에 들어가지 않기 때문이다. 없으면 아래 안내가 출력된다.
"""

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DECK = REPO_ROOT / "reports" / "presentation" / "BARAM-2026-presentation.html"
DEFAULT_OUTPUT = REPO_ROOT / "reports" / "presentation" / "BARAM-2026-presentation.pdf"

SLIDE_WIDTH = "1280px"
SLIDE_HEIGHT = "720px"
EXPECTED_SLIDES = 27


def explainMissingDependency(error):
  """막다른 길로 만들지 않는다 — 무엇을 해야 하는지까지 적는다."""
  print(f"[중단] playwright를 쓸 수 없습니다: {error}", file=sys.stderr)
  print("", file=sys.stderr)
  print("해결 방법 두 가지 중 하나를 고르세요.", file=sys.stderr)
  print("", file=sys.stderr)
  print("  ① playwright 설치 (자동화 경로)", file=sys.stderr)
  print("     python -m pip install playwright", file=sys.stderr)
  print("     python -m playwright install chromium", file=sys.stderr)
  print("     python scripts/export_presentation_pdf.py", file=sys.stderr)
  print("", file=sys.stderr)
  print("  ② 브라우저에서 직접 인쇄 (설치 없이)", file=sys.stderr)
  print(f"     {DECK} 를 Chrome/Edge로 열고 Ctrl+P", file=sys.stderr)
  print("     대상 'PDF로 저장' · 용지 방향 '가로' · 여백 '없음' · '배경 그래픽' 체크", file=sys.stderr)
  return 2


def main():
  parser = argparse.ArgumentParser(description="발표 HTML을 PDF로 내보냅니다.")
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                      help=f"출력 PDF 경로 (기본: {DEFAULT_OUTPUT})")
  args = parser.parse_args()

  if not DECK.exists():
    print(f"[중단] 발표 HTML이 없습니다: {DECK}", file=sys.stderr)
    return 1

  try:
    from playwright.sync_api import sync_playwright
  except ImportError as error:
    return explainMissingDependency(error)

  args.output.parent.mkdir(parents=True, exist_ok=True)

  try:
    with sync_playwright() as runner:
      # 로컬에 설치된 Chrome을 먼저 쓰고, 없으면 playwright 번들 chromium으로 떨어진다.
      try:
        browser = runner.chromium.launch(channel="chrome")
      except Exception:
        browser = runner.chromium.launch()

      page = browser.new_page(viewport={"width": 1400, "height": 900})
      page.goto(DECK.as_uri())
      page.wait_for_load_state("networkidle")

      slideCount = page.evaluate("() => document.querySelectorAll('.slide').length")

      # 넘침 검사 — 인쇄하면 잘리는 슬라이드가 있으면 굽기 전에 알린다.
      #
      # 두 가지를 따로 본다. 슬라이드 바닥을 넘는 것만 보면 **flex 칸 안에서 넘쳐
      # 아래 형제 위에 겹쳐 그려지는 경우**를 놓친다(실제로 p22에서 각주와 겹쳤다).
      # 그래서 자손 하나하나의 scrollHeight도 확인한다.
      overflowing = page.evaluate("""() =>
        Array.from(document.querySelectorAll('.slide')).filter(el => {
          const pad = parseFloat(getComputedStyle(el).paddingBottom);
          const top = el.getBoundingClientRect().top;
          let deep = 0;
          let innerOverflow = false;
          el.querySelectorAll('*').forEach(child => {
            const rect = child.getBoundingClientRect();
            if (rect.height > 0) deep = Math.max(deep, rect.bottom - top);
            // 이미지는 object-fit으로 줄어들므로 scrollHeight 비교가 의미 없다.
            // 문턱 2px는 행간 반올림에서 나오는 잔차를 걸러내기 위한 것이다.
            if (child.tagName !== 'IMG' && (child.scrollHeight - child.clientHeight) > 2) {
              innerOverflow = true;
            }
          });
          return (el.clientHeight - pad - deep) < 0
            || (el.scrollHeight - el.clientHeight) > 1
            || innerOverflow;
        }).map(el => el.dataset.page)
      """)

      page.pdf(path=str(args.output), width=SLIDE_WIDTH, height=SLIDE_HEIGHT,
               print_background=True,
               margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
      browser.close()
  except Exception as error:
    return explainMissingDependency(error)

  print(f"저장: {args.output}")
  print(f"슬라이드 {slideCount}장" + ("" if slideCount == EXPECTED_SLIDES
                                    else f" (기대 {EXPECTED_SLIDES}장과 다릅니다)"))
  if overflowing:
    print(f"[경고] 내용이 720px를 넘어 잘리는 슬라이드: {', '.join(overflowing)}", file=sys.stderr)
    return 3
  print("넘치는 슬라이드 없음.")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
