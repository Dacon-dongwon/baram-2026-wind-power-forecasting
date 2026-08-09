# 설계 문서

이 폴더는 전략 PRD 이후의 실행 설계를 보관합니다.

## 문서 목록

| 문서 | 목적 |
|------|------|
| [02-data-modeling-spec.md](02-data-modeling-spec.md) | 공식 데이터 공개 전 준비 가능한 스키마 검증, cutoff, 피처, 검증, 모델 후보, Perplexity 운영 설계 |
| [03-operations-master-plan.md](03-operations-master-plan.md) | 공식 데이터 공개 전 리더보드 제출, 실험 추적, 산출물 검증, 발표 평가 준비 |
| [04-final-solution-blueprint.md](04-final-solution-blueprint.md) | 공식 데이터·평가 코드·baseline 공개 후 최종 데이터 분석, 모델링, 발표 산출물 설계 · 7.1절 M0~M10 상태표, 작업 모델 `lgbm_pooled` · 보정 `bias_metric` · 최종 채점 S3 · **11절 M5 블록 5 산출물 반입(발표 21장·SRP) — 8절은 변경 0줄, 대응표로 차이 기록** |
| [05-feature-set-promotion.md](05-feature-set-promotion.md) | 노트북 랩에서 검증된 피처 3종의 production 승격, 피처셋 config 레이어, 첫 리더보드 제출 설계 · v1.1 구현 완료(G1~G5 통과) · 제출 대기 |
| [06-preprocessing-guardrails.md](06-preprocessing-guardrails.md) | 전처리 허용 범위와 금지 항목, fit 경계 규칙, 과적합 위험 평가, 용어 사용 규범, 자가 점검 체크리스트 · v1.10 Public 실측 4점·기울기 미확정, 6.1절 규칙 원문 용어 대응표 |
| [07-calibration-grid-rejudgment.md](07-calibration-grid-rejudgment.md) | 보정 그리드 확장(±0.060 → ±0.120) fold 재판정 설계(M9) · 노트북 19 측정 설계, 채택 조건 A~E 사전 등록, 제출 방침, 정산 규칙 용어 정합 · **완료 — `narrow` 유지(12절)** |
| [08-physical-spatial-features.md](08-physical-spatial-features.md) | P1 물리·공간 피처 fold 판정 설계(M4) · arm 3종(전단·hub / 밀도·풍력밀도 / source spread), 노트북 20 측정 설계, 채택 조건 A~F 사전 등록, 현장 실측(터빈 제원·두 source의 지면 고도 차·전단지수·밀도), 구현 위험 · **완료 — 세 arm 전부 기각, 통제군 550 피처 유지(6절)** |
| [09-transfer-rate-submissions.md](09-transfer-rate-submissions.md) | 전이율 측정 제출 사전 등록(M10) · S5~S8이 재는 것은 후보가 아니라 **로컬 fold Δ가 2025로 얼마나 옮겨오는가**. 증폭 판정선·잡음 척도를 결과 이전에 고정, 넷 다 **최종 채점 후보 아님**(최종은 S3 유지) · **사이클 종합 완료 — S5·S6·S7 셋 다 증폭 아님. "로컬에서 작은 것은 2025에서도 작다"(16.5절). S8은 미제출** |
| [10-fold-oof-ensemble.md](10-fold-oof-ensemble.md) | fold OOF 앙상블 사전 등록(M5) · 후보 E1(시드 평균) · E2(모델 평균) · E3(계층 평균), 단순 평균만 쓰고 가중치를 fit하지 않는다, 채택 조건 A~F와 반증 조건 사전 등록, **CatBoost 채택 + 실행처는 로컬**(측정 근거 3.2절) · **사이클 종료 — E1·E2·E3 셋 다 기각, 운영 불변**(12~16절). 기전은 실재하나 `total`의 절반에만 닿았다 — `Δ(1-NMAE)` 9/9인데 `FICR`이 계단이라 밴드를 못 건넜다. `ρ_e` 첫 실측(같은 계열 `0.9877` · 다른 계열 `0.9673`) |
| [11-residual-decomposition-and-final-week-plan.md](11-residual-decomposition-and-final-week-plan.md) | 잔차 분해 진단 사전 등록(M11)과 마지막 주 계획 · 총점 개선의 88%가 `FICR`을 통과하고 오라클 상한 회수율이 18%라는 근거로 남은 두 축(**M12** 조건부 결정규칙 · **M13** 시퀀스 신경망 + SCADA 보조 타깃)을 연다 · **채택 조건을 성분별 A~G로 개정**(부호 `9/9 → 7/9`, 밴드 순증 E와 창 부호 G 신설 — M12·M13에만 적용하고 소급하지 않는다) · 시퀀스 신경망 실행처를 **Colab Pro GPU**로 열되 `lgbm`·`cat`은 로컬 유지 |
| [12-conditional-decision-rule.md](12-conditional-decision-rule.md) | 조건부 결정규칙 사전 등록(M12) · M11이 "여지는 칸이 아니라 행에 있다"로 끝났으므로 점추정 규칙을 **행마다 조건부 분포 위에서 기대 정산 이득을 최대화하는 점**으로 바꿀지 판정한다 · 후보 둘(C1 잔차 규모 · C2 분위 회귀)과 채택 불가 진단 arm 셋, 목적함수·격자·복원 규칙을 결과 이전에 고정 · 채택 조건은 설계서 11 5.2절 A~G 그대로이며 `K = 2` → 실효 문턱 `0.004582`, **조건 E는 「통제군 보정 후 → 후보」 쌍**(5.4절) |

## 작성 전제

2026-07-06 공식 데이터 공개 전 문서는 가정과 재검증 항목을 분리하고,
공개 후 문서는 실제 파일명, 컬럼명, 단위, 결측 패턴, 타임스탬프 기준을 확인한 뒤 작성합니다.
사전 워크숍 사진에서 얻은 정보는 출발점일 뿐, 공식 데이터 스키마보다 우선하지 않습니다.
