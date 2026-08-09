# 2026 BARAM 풍력발전량 예측 AI 경진대회

[![CI](https://github.com/Dacon-Organization/baram-2026-wind-power-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Dacon-Organization/baram-2026-wind-power-forecasting/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> 한국동서발전 · GS E&R · 태백가덕산풍력발전 주최/주관, 데이콘 운영
> **핵심 과제: 기상예보 데이터 기반 KPX 그룹별 시간 단위 풍력발전량 예측**

이 프로젝트는 `제3회 풍력발전량 예측 AI 경진대회 - BARAM 2026` 참가를 위한
문제 정의, 데이터 설계, 모델링, 제출 운영, 산출물 검증 자료를 관리합니다.

2026-07-06 공식 데이터 공개 후에는 실제 배포 파일, 평가 산식 코드, baseline을 기준으로
이전 가정을 재검증하고, `확정 / 재검증 필요 / 실험 후보 / 제외` 상태를 분리해 관리합니다.

기존 `Dacon-Organization/Dacon` 모노레포의 BARAM 폴더 이력을 보존해 독립
저장소로 분리했습니다. 과거 PR 기록은
[Dacon 저장소](https://github.com/Dacon-Organization/Dacon/pulls?q=is%3Apr+baram)에
남아 있습니다.

---

## 1. 대회 개요

| 항목 | 내용 |
|------|------|
| 대회명 | 제3회 풍력발전량 예측 AI 경진대회 - BARAM 2026 |
| 주제 | 기상예보 데이터 기반 풍력발전량 예측 AI 모델 개발 |
| 주최/주관 | 한국동서발전, GS E&R, 태백가덕산풍력발전 |
| 운영 | 데이콘 |
| 참가자격 | 국내·외 대학생 및 대학원생, 졸업예정자 및 취업준비생 |
| 사용 가능 언어 | Python |
| 대회 기간 | 2026-07-06 10:00 ~ 2026-08-14 10:00 |
| 1차 제출물 | 모델 예측 결과 CSV |
| 2차 제출물 | train/inference 분리 코드, 모델, 외부데이터, 발표 PDF, 자격 증빙 |

공식 안내: [Dacon 대회 페이지](https://dacon.io/competitions/official/236727/overview/description)

---

## 2. 현재 확정한 작업 순서

1. **전략 PRD**
   문제 정의, 시장/제도 맥락, 평가식, 데이터 팩트 레저, 실격 방지 원칙을 먼저 고정합니다.

2. **데이터·모델링 설계서**
   공식 데이터 공개 직후 스키마 검증, 피처 설계, 검증 분할, 모델 후보, 실험 추적 체계를 확정합니다.

3. **운영 마스터플랜**
   제출 일정, 리더보드 운영, 산출물 재현성, 2차 발표 준비, 역할 분담을 관리합니다.

4. **LLM Wiki와 공식 자료 미러**
   공식 데이터·baseline·평가 코드의 로컬 위치, hash, 요구사항, 문제 정의, 시장 조사, 제출 복구 규칙을 LLM이 바로 읽을 수 있게 정리합니다.

---

## 3. 빠른 시작

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --disable-pip-version-check -r requirements-ci.txt
python -m pytest -q
python scripts/check_notebook_integrity.py
```

학습·추론 CLI 확인:

```powershell
$env:PYTHONPATH = "src"
python -m baram.train --help
python -m baram.inference --help
```

## 4. 핵심 데이터 팩트

| 항목 | 현재 상태 | 내용 |
|------|-----------|------|
| 예측 대상 | 확정 | `KPX Group 1`, `KPX Group 2`, `KPX Group 3` |
| 그룹 용량 | 확정 | 21.6MW / 21.6MW / 21.0MW |
| 터빈 수 | 확정 | Group 1: 6기, Group 2: 6기, Group 3: 5기 |
| 터빈 모델 | 확정 | Group 1/2: VESTAS V126, Group 3: UNISON U136 |
| 총 설비용량 | 확정 | 64.2MW |
| 총 터빈 수 | 확정 | 17기 |
| 그룹 위치/지명 | 판독 불확실 | 지명은 단정하지 않고 색상 기반 그룹-터빈 매핑만 사용 |
| 학습 기상 데이터 | 확정 | 2022-2024 LDAPS, GFS |
| 학습 label | 확정 | Group 1/2: 2022-2024, Group 3: 2023-2024 |
| 평가 기상 데이터 | 확정 | 2025 LDAPS, GFS |
| 평가 SCADA/KPX label | 확정 | 제공되지 않음 |
| 예측 기준시점 | 확정 | D-1 14:00 KST |
| 예보 리드타임 | 확정 | 공식 파일 `data_available_kst_dtm` 기준 12~35시간 |

상세 근거표는 [전략 PRD](docs/groundwork/01-strategy-prd.md)와
[최종 설계서](docs/design/04-final-solution-blueprint.md)를 기준으로 합니다.

---

## 5. 폴더 구조

```text
baram-2026-wind-power-forecasting/
├── .github/workflows/ci.yml
├── AGENTS.md
├── DATA_SOURCES.md
├── LICENSE
├── README.md
├── data/
│   └── raw/
│       └── open/
│           ├── README.md
│           └── MANIFEST.md      # 원본 데이터 hash. 실제 CSV/XLSX는 Git 미추적
├── docs/
│   ├── README.md
│   ├── groundwork/
│   │   └── 01-strategy-prd.md
│   └── design/
│       ├── README.md
│       ├── 02-data-modeling-spec.md
│       ├── 03-operations-master-plan.md
│       └── 04-final-solution-blueprint.md
├── llm-wiki/
│   ├── README.md
│   ├── 00-source-map.md
│   ├── 01-problem-definition.md
│   ├── 02-requirements.md
│   ├── 03-market-research.md
│   ├── 04-versioning-recovery.md
│   ├── 90-perplexity-research-brief.md
│   └── 99-session-handoff/
├── references/
│   └── official/
│       ├── README.md
│       └── notebooks/
│           ├── baseline.ipynb
│           └── evaluation_metric.ipynb
├── src/baram/
├── tests/
├── notebooks/
└── dev/
    └── dashboard/
        ├── index.html
        └── log/
```

---

## 6. 진행 현황

- [x] 사전 워크숍 자료, 데모 노트북, 공식 안내 1차 판독
- [x] 전략 PRD 작성
- [x] 데이터·모델링 설계서 작성
- [x] Perplexity 리서치 결과 반영 1회차
- [x] Perplexity 2차 질문 패키지 작성
- [x] Perplexity 2차 재검증 결과 반입
- [x] 운영 마스터플랜 작성
- [x] 공식 데이터·평가 산식·baseline 반영 최종 설계
- [x] 공식 데이터 로컬 미러·baseline/평가 코드 참조·LLM Wiki 구조 정리
- [x] Perplexity P3-1~P3-4 리서치 결과 원문 반입 및 LLM Wiki 갱신
- [x] 평가 산식 재현 코드와 metric 노트북 작성
- [x] 베이스라인 재현 학습·추론 파이프라인 구축
- [x] 제출 검증 CLI와 실행 registry 구축
- [x] 아홉 fold 채점 체계와 잡음 척도 실측 (`σ_paired` 0.00211 · 순위 문턱 0.0036)
- [x] `lgbm_pooled` + `bias_metric` 승격과 리더보드 제출 7회 (S1~S7)
- [x] 사전 등록 사이클 M9·M4·M5 판정 — **후보 여덟 전부 기각, 운영 조합 불변**
- [x] 전이율 측정(M10) — 로컬에서 작은 것은 2025에서도 작다 (셋 다 증폭 아님)
- [x] 발표 슬라이드 21장과 Short Research Paper ([reports/](reports/))
- [ ] **마감 전 최종 채점 파일을 S3(`1511550`)로 되돌리기** — 대회가 S7을 자동 선택한 상태

작업 진척: [프로젝트 대시보드](dev/dashboard/index.html)

## 7. 데이터와 라이선스

공식 CSV/XLSX 원자료는 대회 참여 목적으로만 로컬에 보관하며 Git에 포함하지
않습니다. 파일 크기와 SHA-256은
[공식 데이터 manifest](data/raw/open/MANIFEST.md)에서 확인할 수 있습니다.

직접 작성한 코드와 문서는 [MIT License](LICENSE)를 적용합니다. 공식 데이터와
참조 노트북 등 제3자 자료는 MIT 대상이 아니며 원 이용 조건을 따릅니다. 자세한
경계는 [DATA_SOURCES.md](DATA_SOURCES.md)와 [NOTICE.md](NOTICE.md)를 참고하세요.

## 8. 기여와 CI

모든 변경은 개인 브랜치, PR, 공통 GitHub Actions와 squash merge 흐름을 따릅니다.
필수 검증과 데이터 취급 규칙은 [AGENTS.md](AGENTS.md)에 정리되어 있습니다.
