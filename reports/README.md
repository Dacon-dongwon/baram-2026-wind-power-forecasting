# 발표·논문 산출물

M5 블록 5(설계서 04 8절·11절)의 결과물입니다. **모델을 다시 학습하지 않고**,
커밋된 노트북 출력과 설계 문서의 숫자만으로 만들었습니다.

## 파일

| 경로 | 내용 |
|------|------|
| [srp/BARAM-2026-short-research-paper.md](srp/BARAM-2026-short-research-paper.md) | Short Research Paper — 본문 |
| [presentation/BARAM-2026-presentation.html](presentation/BARAM-2026-presentation.html) | 발표 슬라이드 21장 (1280×720 · 인쇄용) |
| `figures/srp/*.png` | 발표·SRP 그림 5장 |

## 발표 PDF 만들기

2차 제출물의 발표 PDF는 **커밋하지 않습니다.** 정본은 HTML이고 아래가 재현 경로입니다.

```powershell
python scripts/export_presentation_pdf.py
```

playwright가 없으면 스크립트가 설치 방법과 수동 인쇄 절차를 함께 출력합니다.
수동 경로는 HTML을 Chrome/Edge로 열고 `Ctrl+P` → 대상 **PDF로 저장** ·
용지 방향 **가로** · 여백 **없음** · **배경 그래픽** 체크입니다.

## 그림 다시 만들기

```powershell
python scripts/make_srp_figures.py
```

숫자는 스크립트 안에 상수로 박혀 있고 각 상수 위에 출처(설계서 절·노트북 번호)를
적어 두었습니다. **원자료도 학습된 모델도 필요하지 않습니다.**

## 서사의 축

이 산출물은 "무엇을 채택했나"가 아니라 **"무엇을 사전 등록하고 어떻게 채점했나"**로
씌어 있습니다. M4·M9·M5 세 사이클이 전부 기각이고, **그것이 이 프로젝트의 결과**입니다.
운영 조합(`lgbm_pooled` · `bias_metric` · `spatial_idw2_all_group` · seed 42)은
7주 동안 바뀌지 않았고 **M5도 그것을 바꾸지 않았습니다.**
