# 최종 설계서: 공식 데이터·평가식·Baseline 반영

> 작성일: 2026-07-06 KST  
> 상태: 공식 배포 데이터와 평가 코드 확인 후 실행 설계  
> 입력 자료: `open/`, `baseline.ipynb`, `평가_산식 코드.ipynb`, 3조 분석 노트북·Short Research Paper, 데이터분석/EDA 강의 노트북  
> 범위: 데이터 분석 구조, 모델링 파이프라인, 평가 최적화, 발표·산출물 구성. 실제 학습 코드 구현은 다음 작업으로 분리한다.

---

## 0. 이번 설계의 결론

공식 데이터와 baseline이 공개되면서 이전 문서의 `공식 공개 후 재검증` 항목 중 핵심은 아래처럼 확정한다.

| 항목 | 최종 판단 |
|------|-----------|
| 데이터 구조 | `train/`, `test/`, `sample_submission.csv`, `info.xlsx`, `data_description.md` 구조 확정 |
| 예측 대상 | 2025년 8,760시간의 `kpx_group_1/2/3` 발전량 |
| 단위 | target은 `kWh`, capacity는 1시간 기준 `21,600/21,600/21,000 kWh` |
| 기상 격자 | LDAPS는 시각당 16개 격자, GFS는 시각당 9개 격자 |
| 예보 사용 가능 시각 | `data_available_kst_dtm` 제공. 각 24시간 forecast block은 전일 13:00 KST 사용 가능 |
| forecast lead | `forecast_kst_dtm - data_available_kst_dtm` 기준 12~35시간 |
| label 기간 | Group 1/2는 2022-2024 중심, Group 3은 2023-2024만 유효 |
| 평가 산식 | `0.5 * (1-NMAE) + 0.5 * FICR` 공식 코드로 확정 |
| 평가 필터 | 실제 발전량이 그룹 capacity의 10% 이상인 시간만 평가 |
| FICR 구간 | 시간별 error rate `<=6%: 4원/kWh`, `<=8%: 3원/kWh`, 그 외 0 |

전략의 중심은 `기상예보 후처리 + 그룹별 발전량 변환 + 정산 구간 보정`이다. baseline의 RandomForest는 제출 형식 확인용으로 재현하되, 최종 경쟁 모델의 기준선은 LightGBM/CatBoost 계열 tabular NWP 모델과 metric-aware calibration으로 둔다.

---

## 1. 벤치마킹한 구조를 BARAM에 옮기는 방식

### 1.1 3조 분석 노트북에서 가져올 것

3조 노트북의 강점은 분석을 코드 나열이 아니라 `Decision Box -> 검증 -> robustness -> 결론`으로 닫는 구조다. BARAM 노트북도 같은 틀을 쓴다.

| 3조 구조 | BARAM 적용 |
|----------|------------|
| 연구 질문과 목차를 먼저 제시 | "어떤 기상예보 후처리가 발전량과 정산점수를 동시에 올리는가"로 질문 고정 |
| Decision Box로 설계 선택 기록 | grid aggregation, cutoff, validation, model, calibration 선택마다 결정표 작성 |
| 파일럿 검증 후 전체 실행 | 작은 기간/일부 fold smoke test 후 전체 학습 |
| 품질 진단과 lineage 검증 | 파일 hash, timestamp, grid 수, lead hour, 결측, capacity 초과 진단 |
| parameter sweep과 robustness | aggregation 방식, hub-height 보정, validation fold, 보정 계수 sweep |
| Short Research Paper형 결론 | 발표 PDF는 문제-데이터-방법-결과-적용 가능성 흐름으로 구성 |

### 1.2 데이터분석 강의 노트북에서 가져올 것

EDA 노트북의 `데이터 파악 -> 전처리 -> 속성 탐색 -> 시각화 -> 해석` 순서를 BARAM 공식 분석 노트북의 기본 장 구조로 삼는다.

| 강의 구조 | BARAM 적용 |
|-----------|------------|
| 데이터 출처·크기·컬럼 확인 | 배포 파일 inventory와 schema audit |
| 결측치, dtype, 기술통계 | label/SCADA/weather 결측률, 범위, capacity violation |
| value_counts와 그룹별 집계 | grid 수, lead hour, 월/시간/그룹별 발전량 분포 |
| 간단한 시각화 후 문장 해석 | power curve, wind rose, 계절·시간 heatmap마다 해석 문단 작성 |
| 스토리텔링 | 발표는 배경-문제-해결-검증-적용 순서로 압축 |

### 1.3 Baseline에서 유지할 것과 버릴 것

| 항목 | 유지 | 개선 |
|------|------|------|
| 데이터 로드 | `utf-8-sig`, 공식 경로, target/capacity 상수 | 경로 config화, 원본 hash 기록 |
| 피처 | LDAPS/GFS 시각별 집계, calendar sin/cos | mean만 쓰지 않고 std/min/max/nearest/IDW 추가 |
| 모델 | 그룹별 label 유효기간에 맞춰 별도 학습 | LightGBM/CatBoost, fold별 OOF, ensemble 추가 |
| 후처리 | 0~capacity clipping | valid-hour/FICR 기준 bias calibration 추가 |
| 제출 | sample submission 형식 유지 | train/inference 분리, submission ledger/hash 기록 |
| 한계 | 빠른 제출 가능 | validation, metric 재현, SCADA 활용, 설명 가능성이 부족 |

---

## 2. 공식 데이터 판독 결과

### 2.1 파일과 행 수

| 파일 | 행 수 | 열 수 | 핵심 의미 |
|------|------:|------:|-----------|
| `train/ldaps_train.csv` | 420,864 | 35 | 2022-2024 LDAPS, 시각당 16개 grid |
| `train/gfs_train.csv` | 236,736 | 40 | 2022-2024 GFS, 시각당 9개 grid |
| `train/train_labels.csv` | 26,304 | 4 | 2022-01-01 01:00부터 2025-01-01 00:00까지 시간별 label |
| `train/scada_vestas_train.csv` | 157,819 | 37 | VESTAS 12기 10분 단위 power/ws/wd |
| `train/scada_unison_train.csv` | 105,264 | 16 | UNISON 5기 10분 단위 power/ws/wd |
| `test/ldaps_test.csv` | 140,160 | 35 | 2025 LDAPS, 시각당 16개 grid |
| `test/gfs_test.csv` | 78,840 | 40 | 2025 GFS, 시각당 9개 grid |
| `sample_submission.csv` | 8,760 | 5 | 2025년 시간별 제출 양식 |

### 2.2 label 품질에서 바로 반영할 사실

| 그룹 | non-null | 결측 | 최댓값 | capacity 초과 | 평가 대상 후보 `>=10%` |
|------|---------:|-----:|-------:|--------------:|------------------------:|
| Group 1 | 26,200 | 104 | 21,275.305 | 0 | 15,915 |
| Group 2 | 26,201 | 103 | 21,362.084 | 0 | 15,891 |
| Group 3 | 17,538 | 8,766 | 21,130.674 | 38 | 9,414 |

설계 결정:

- Group 3의 2022년 결측은 학습 제외하고, Group 3 fold는 2023-2024 중심으로 별도 관리한다.
- Group 3의 capacity 초과 38건은 label 오류로 단정하지 않고 `capacity_violation_flag`로 기록한다. metric 계산의 actual은 공식 코드처럼 그대로 쓰되, 학습 target clipping 여부는 실험으로 비교한다.
- 평가 필터가 actual 기준이므로 validation에서는 `actual >= 0.1 * capacity` 구간 점수를 별도 추적한다.

### 2.3 forecast metadata 결정

| 항목 | 확정값 |
|------|--------|
| LDAPS grid 수 | 모든 forecast 시각에서 16 |
| GFS grid 수 | 모든 forecast 시각에서 9 |
| train/test forecast lead | 12~35시간 |
| 사용 가능 시각 | `data_available_kst_dtm` |
| 제출 예측 시각 | `forecast_kst_dtm` |

이전 문서의 `h016~h039` 판독은 공식 파일 기준으로 더 이상 우선하지 않는다. 실제 구현에서는 `data_available_kst_dtm`과 `forecast_kst_dtm`의 차이로 lead를 계산한다.

---

## 3. 최종 노트북 설계

3조 노트북처럼 실행 결과와 의사결정이 남는 분석 노트북을 먼저 만들고, 제출용 코드는 별도 `.py`로 분리한다.

| 순서 | 노트북 | 목적 | 핵심 Decision Box |
|------|--------|------|-------------------|
| 00 | `00_official_data_audit.ipynb` | 파일·스키마·시간·grid·label 품질 잠금 | 원본 데이터 보관, label 결측/초과 처리 |
| 01 | `01_metric_reproduction.ipynb` | 평가 코드 포팅과 holdout score 검증 | valid mask, FICR 단가, capacity 단위 |
| 02 | `02_eda_weather_scada_labels.ipynb` | label/SCADA/weather 관계 탐색 | SCADA를 학습 보조로만 쓰는 범위 |
| 03 | `03_feature_lab.ipynb` | P0/P1 피처 후보 비교 | grid pooling, hub-height, air density |
| 04 | `04_modeling_scoreboard.ipynb` | baseline부터 앙상블까지 fold scorecard | 모델 후보, fold 평균과 그룹별 안정성 |
| 05 | `05_submission_and_calibration.ipynb` | 정산금 보정, clipping, 제출 파일 생성 | 최종 파일 선택과 Public 과적합 방지 |

각 노트북은 마지막 셀에 `결정 로그`, `검증 결과`, `다음 실험`을 남긴다. 발표 자료에는 노트북의 표와 그림을 그대로 재사용한다.

---

## 4. 코드 아키텍처

제출 검증 요구 때문에 train과 inference는 반드시 분리한다.

```text
baram-2026-wind-power-forecasting/
├── notebooks/
│   ├── 00_official_data_audit.ipynb
│   ├── 01_metric_reproduction.ipynb
│   ├── 02_eda_weather_scada_labels.ipynb
│   ├── 03_feature_lab.ipynb
│   ├── 04_modeling_scoreboard.ipynb
│   └── 05_submission_and_calibration.ipynb
├── src/
│   └── baram/
│       ├── config.py
│       ├── io.py
│       ├── schema.py
│       ├── metrics.py
│       ├── validation.py
│       ├── features/
│       │   ├── calendar.py
│       │   ├── weather_grid.py
│       │   ├── wind_physics.py
│       │   └── scada.py
│       ├── models/
│       │   ├── baseline_random_forest.py
│       │   ├── gbm.py
│       │   └── ensemble.py
│       ├── train.py
│       └── inference.py
├── configs/
│   ├── baseline_rf.yaml
│   ├── lgbm_p0.yaml
│   └── ensemble_final.yaml
├── outputs/
│   ├── audit/
│   ├── experiments/
│   ├── models/
│   └── submissions/
└── reports/
    ├── figures/
    └── final_presentation_outline.md
```

원본 대회 데이터는 사용 제한이 있으므로 Git에 커밋하지 않는다. `data/`가 필요하면 `.gitignore`와 `data/README.md`만 두고, 실제 CSV/XLSX는 로컬에 보관한다.

---

## 5. 피처 설계

### 5.1 P0: baseline을 바로 이기는 안전 피처

| 피처군 | 내용 | 이유 |
|--------|------|------|
| Calendar | hour/month/dayofweek/weekend, sin/cos | baseline 유지 |
| Lead | `lead_hour = forecast - available` | 12~35시간 예보 오차 구조 반영 |
| LDAPS/GFS grid stats | 변수별 mean/std/min/max/q25/q75 | mean만 쓰는 baseline 개선 |
| Wind speed | u/v 성분별 `sqrt(u^2+v^2)` | 풍력 변환의 핵심 |
| Wind direction | u/v 기반 sin/cos, 원형 평균 | 방향 discontinuity 방지 |
| Source spread | LDAPS와 GFS 같은 물리량 차이 | 모델 간 forecast disagreement |
| Capacity/group static | capacity, group id, turbine type | 그룹별 모델 또는 pooled 모델 선택용 |

### 5.2 P1: 물리·공간 피처

| 피처군 | 내용 | 주의 |
|--------|------|------|
| Nearest/IDW grid | `info.xlsx` 터빈 좌표와 grid 좌표 거리 기반 pooling | 좌표 변환 검증 필요 |
| Hub-height wind | 80m/100m 또는 10m/50m 기반 117m 보정 | 0풍속 clipping, alpha 안정화 필요 |
| Air density | 온도, 기압, 습도 기반 | 단위 K/Pa 확인 |
| Wind power density | `0.5 * rho * v^3` | 이상치 clipping |
| Terrain proxy | grid 고도, 공간 gradient | 외부 DEM 없이 제공 변수만 사용 |
| SCADA power curve | train SCADA와 label 관계로 그룹별 curve 학습 | 평가 기간 SCADA lag 사용 금지 |

**2026-08-05 갱신 — 이 표를 실측으로 깎았다** ([설계서 08](08-physical-spatial-features.md) 2·4절).
공식 데이터 공개 전에 쓴 표라 "확인 필요"로만 남아 있던 항목들을 원자료에서 직접 쟀고,
**여섯 줄 중 셋은 이 데이터에서 성립하지 않는다.**

| 후보 | 판정 | 근거 (실측) |
|------|------|-------------|
| Nearest/IDW grid | **채택 완료** | M0~M3에서 이미 승격됐다(`spatial_idw2_all_group`, 231 피처) |
| Hub-height wind | **M4 arm `P1a`** | hub height는 세 그룹 전부 **117 m**. 주 경로는 **LDAPS**다 — GFS 지면이 `415.3 m` 낮아 GFS의 100 m AGL은 hub보다 `461 m`, LDAPS 지면보다도 `344 m` 아래다 |
| Air density | **M4 arm `P1b`** | `ρ` 중앙값 `1.1166 kg/m³`, 1~99% `1.0426~1.2229`(폭 16.1%). 단독으로는 값이 거의 없고 `ρ·v³`의 **곱**이 값을 한다 |
| Wind power density | **M4 arm `P1b`** | `v³` 단독은 단조 변환이라 트리에 **정확히 0**을 더한다 |
| Terrain proxy | **제외** | `surface_0_h`가 16격자 각각에서 **유일값 1개**(시간 불변)라 집계·pooling 후 상수다. 그룹 간 차이는 `pooled_group_id`가 이미 담는다 |
| SCADA power curve | **제외** | `data/raw/open/test/`에 SCADA 파일이 **없다.** 추론 시각에 적용할 입력이 존재하지 않는다 |

표에 없던 **source spread**(설계서 04 5.1절 P0에 적혀 있었으나 구현된 적 없음)를 M4 arm
`P1c`로 올린다. 다만 물리량마다 골라야 한다 — `surface_0_sp`의 spread는 지형 차가 지배하고
상대습도는 두 source의 정의가 다르다(LDAPS 최대 110.38% vs GFS 100.00% 절단).

### 5.3 P2: 고급 실험

| 후보 | 조건 |
|------|------|
| Group pooled model + group embedding | 그룹별 데이터 부족과 공통 패턴을 함께 잡을 때 |
| Quantile ensemble | FICR 임계값 주변 bias를 조정할 때 |
| Chronos/AutoGluon 보조 baseline | 로컬 실행, 공개일, 라이선스, covariate 지원을 model registry에 기록한 뒤 |
| 외부 데이터 | 공식 허용 규칙, 공개시각, 재현 경로가 확인된 뒤 |

---

## 6. Validation과 Scoreboard

random split은 금지한다. 모든 validation은 시간 순서를 지킨다.

| Fold | Train | Valid | 목적 |
|------|-------|-------|------|
| F0 Year Holdout | 2022-01-01 ~ 2023-12-31 | 2024 전체 | 2025 유사 1년 holdout |
| F1 Winter/Spring | 2022-01-01 ~ 2023-12-31 | 2024-01-01 ~ 2024-05-31 | 겨울·봄 저온/강풍 패턴 |
| F2 Summer/Fall | 2022-01-01 ~ 2023-12-31 | 2024-06-01 ~ 2024-10-31 | 장마·태풍·저풍속 패턴 |
| F3 Group 3 Focus | 2023-01-01 ~ 2023-12-31 | 2024 전체 | Group 3 label 짧음 대응 |
| F4 Recent Rolling | 2023-01-01 ~ 2024-06-30 | 2024-07-01 ~ 2024-12-31 | 최신 분포 안정성 |

**2026-07-27 정정.** F1·F2의 train을 "2022-2023 + 2024 일부 제외"로 적었던 초판은 valid가
2024 앞부분인데 train에 2024 뒷부분이 들어가 위 문장("모든 validation은 시간 순서를 지킨다")과
충돌했다. 미래로 과거를 예측하는 fold이며 설계서 06 2.1절의 절대 금지 항목이다.
fold별 **목적은 유지**하고 **구간만** 시간 순서를 지키도록 재계산했다
(노트북 13 Decision Box ⑲). Group 3 라벨이 2023-01-01 시작임을 확인해 F4의 train 시작도
2023-01-01로 맞췄다. F0에 있던 "Group 3은 2023" 단서는 코드가 `notna()` 마스크로
자동 처리하므로 표에서 뺐다.

Group 3 라벨이 2023부터라 **검증 구간을 2023으로 옮기는 fold는 만들 수 없다.**
따라서 위 다섯 fold의 valid는 전부 2024 안에 있으며, "다른 해에서도 순위가 유지되는가"는
이 데이터로 답할 수 없는 질문으로 남는다.

scoreboard는 아래 지표를 모두 기록한다.

- `total_score`, `one_minus_nmae`, `ficr`
- 그룹별 NMAE/FICR
- valid-hour score와 전체-hour MAE
- 월별/시간대별 error
- `<=6%`, `6~8%`, `>8%` 비율
- capacity clipping 전후 차이
- Public 제출 여부, 제출 hash, Dacon submission id

---

## 7. 모델링 로드맵

### 7.1 단계별 모델

| 단계 | 모델 | 목적 | 상태 |
|------|------|------|------|
| M0 | baseline RandomForest 재현 | 공식 baseline과 제출 형식 확인 | 완료 |
| M1 | Ridge/ElasticNet | 피처 sanity check와 과적합 감지 | 완료 |
| M2 | LightGBM/CatBoost 그룹별 모델 | 1차 주력 | **완료 — 채택하지 않음** |
| M3 | pooled GBM + group id | 그룹 간 공통 기상 반응 학습 | **완료 — `lgbm_pooled` 채택** |
| M4 | P1 물리·공간 피처 포함 GBM | 성능 개선 후보 | **설계 완료 — 노트북 20 미작성** ([설계서 08](08-physical-spatial-features.md)) |
| M5 | fold OOF 기반 ensemble | 그룹·계절 안정성 확보 | 미착수 — M8 뒤로 미룸 |
| M6 | metric-aware calibration | FICR 구간과 capacity normalized error 보정 | **완료 — `bias_metric` 채택** |
| M7 | 채점 대상 정렬 학습 | 평가 행 필터가 만든 체계적 과소예측을 원인 쪽에서 교정 | **완료 — 전환하지 않음** |
| M8 | 제출 배관 | 채택된 `lgbm_pooled` + `bias_metric`을 train/inference CLI에 태운다 | **완료 — S3·S4 제출·회수까지 끝. 최종 채점은 S3** |
| M9 | 보정 그리드 확장 재판정 | `APPLIED_BIAS_GRID`를 `narrow`(±0.060) → `wide`(±0.120)로 옮길지 아홉 fold로 판정 | **완료 — `narrow` 유지. 옮기지 않는다** ([설계서 07](07-calibration-grid-rejudgment.md) 12절 · 노트북 19) |

**M2·M3 결과 (2026-07-27, 노트북 15).** 후보 6종을 사전 등록해 아홉 fold에서 채점한
결과, 그룹별 GBM(M2)과 pooled GBM(M3)의 **점수 차이는 문턱의 0.23배로 확정할 수 없었다.**
갈린 것은 부호다 — pooled 둘만 챔피언 대비 9/9 양수였고, 그룹별 둘은 F5·F8에서 음수로
내려가 설계서 06 5.4절 셋째 칸에 걸렸다. 그래서 M2는 완료하되 채택하지 않는다.

작업 모델은 **`lgbm_pooled`**다. `cat_pooled`와 점수가 구분되지 않는데(문턱의 0.08배)
학습이 4.56배 싸다. `cat_pooled`는 최종 제출 후보로만 남긴다.
XGBoost는 후보 수를 누르기 위해 M2에서 제외했다(노트북 15 Decision Box ㉔).

**M6 착수 (2026-07-27, 노트북 16).** 보정 후보 6종을 사전 등록하고 `src/baram/calibration.py`로
구현했다. `none`(통제군) · `bias_mae` · `bias_metric` · `affine_metric` · `binned_metric` ·
`isotonic`이며 전부 **설비용량 정규화 공간**에서 정의된다 — 그래야 설비용량이 다른 세 그룹이
파라미터를 공유하고, Group 3 라벨이 0행인 학습 창(`W_2022`)에서도 보정이 정의된다.

세 가지를 노트북 16의 Decision Box로 못 박았다.

- **㉗ fit 범위**: 학습 창 내부 expanding-window 3분할 OOF에서만 fit한다. 검증 구간 직접
  fit(`oracle_fit`)은 상한 진단으로만 쓰고 표에 누수임을 명시한다. 블록 수를 늘리는 대신
  같은 OOF를 "3블록 전체 / 마지막 블록만"으로 다시 fit해 **추가 학습 0회로 민감도를 보인다.**
- **㉘ 목적함수**: FICR 단독이 아니라 `total_score`다. FICR은 6% 안에서 완전히 평평하므로
  FICR만 보면 이미 안전한 행의 정확도를 얼마든지 버려도 손실이 없고, 그 손실은 1-NMAE에만
  나타난다. 7.2절의 후보 선택 규칙을 목적함수 단계에서 지키는 선택이다.
- **㉙ 채택 조건**: 결과를 보기 전에 다섯 조건을 등록했다 — 부호 9/9 · Δ 평균 > 0.0036 ·
  OOF 분할 민감도 판정 일치 · F0 재현 게이트 · terms·프레임 경로 일치. 하나라도 어긋나면
  채택하지 않는다. **5.4절 둘째 칸의 "잠정 채택"도 M6에서는 채택으로 보지 않는다** —
  보정은 파이프라인에 상시 붙는 변환이라 되돌리기 비용이 피처 하나를 넣고 빼는 것과 다르다.

노트북 16은 **후보 성적보다 오라클 상한을 먼저 잰다.** 보정은 파라미터가 1~5개뿐이라 Δ가
작게 나올 것이 거의 확실하고, 그때 "방향 자체가 무력한 것"과 "후보가 약한 것"을 구분할
장치가 없으면 어느 쪽으로도 결론을 낼 수 없다. 상한이 문턱보다 작으면 후보 성적을 볼
필요 없이 M6는 기각이다.

**M6 결과 (2026-07-28, 노트북 16 실행 — 커밋 `6f8072a`).** Decision Box ㉙의 다섯 조건을 모두
통과해 **`bias_metric`을 채택했다** — 설비용량 정규화 공간의 단일 가산 보정이며 창별
`b = +0.056 ~ +0.060`이다. 아홉 fold Δ 평균 `+0.024522`, 최소 `+0.017312`로 문턱의 6.81배이고
부호는 9/9, fold 내부 bootstrap `P(보정 > 무보정)`은 전 fold에서 1.000이다. `bias_mae`·
`affine_metric`·`binned_metric`도 우위 확정이었으나 1위와 2위(`binned_metric`, +0.024494)의
간격이 `0.000028` — 문턱의 0.008배로 구분되지 않아 **파라미터가 1개인 쪽을 남겼다.**
`isotonic`만 부호가 흔들려(6/9) 설계서 06 5.4절 셋째 칸에 걸렸다.

**M6의 전제는 유지됐다.** M6를 고른 근거였던 "개선분이 FICR에서 나온다"는 RandomForest 시절의
관찰이었는데(노트북 11에서 79.6%), `lgbm_pooled`로 다시 재니 FICR 기여율 중앙값이 **99.4%**이고
아홉 fold 전부에서 FICR이 주도했다. 오라클 상한도 실제 밀기 폭 기준 `0.135270`으로 문턱의
37.58배였다 — 방향 자체에는 여지가 남아 있다.

**판정과 별개로 결과가 드러낸 것이 둘이다** (노트북 16 10-2절). 채택은 그대로 두되 다음 작업을
이것이 정한다.

- **채택된 `b`가 그리드 상한에 잘렸다.** `BIAS_GRID`는 `±0.060`인데 `bias_metric`의 `b`가 여섯
  창 중 넷에서 정확히 `+0.060`이다. 그리드는 ㉘이 결과 이전에 고정했으므로 넓히지 않았고, 대신
  **채택된 보정의 크기가 아직 제대로 측정되지 않았다**는 사실을 남긴다. 이 잘림이 `W_2024`에서
  두 목적함수를 같은 값으로 만들어 F6의 metric-aware 순효과를 `0.000000`으로 눌렀다.
- **Δ의 80%는 계단 구조에서 오지 않았다.** 계단을 모르는 `bias_mae`가 `+0.019653`을 가져가고
  metric-aware의 순효과는 `+0.004869`(문턱의 1.35배)다. `bias_mae`가 **여섯 창 전부에서 양수
  `b`(+0.032~+0.060)를 고른 것**은 `lgbm_pooled`가 채점 대상 행에서 체계적으로 낮게 예측한다는
  뜻이며, 원인은 `metrics.py`의 평가 행 필터(`실측 ≥ 설비용량 × 10%` — F0에서 26,352행 중
  14,531행만 채점)다. 모델은 전 구간에서 조건부 평균을 학습하는데 채점은 `y`가 큰 부분집합에서만
  하므로 그 부분집합의 잔차 평균이 구조적으로 양수가 된다.

**그래서 M7이 M4·M5보다 앞선다.** 학습을 채점 대상 행에 정렬하면 보정 없이 같은 몫을 가져올 수
있는지가 다음 질문이다. 누수가 아니다 — 학습 구간의 실측은 이미 알고 있고, 채점되지 않는 행의
예측이 나빠져도 점수에 들어오지 않는다. 정렬 학습이 그 몫을 가져오면 보정은 그 위에서 다시
재야 하므로, M6 채택은 유지하되 **크기는 잠정으로 본다.**

**M7 결과 (2026-08-04, 노트북 17 실행 — 커밋 `9589f65` · 학습 85회 · 2,823s).** arm은
`unscored_weight` 한 축이다 — `full`(1.0, 통제군) · `A`(0.0, 정렬) · `B`(0.25, 가중). **행을
지우지 않고 가중을 0으로 뒀다**: `LIGHTGBM_PARAMS`의 `min_child_samples`는 잎당 행 개수이고
`subsample`은 행 비율이라 둘 다 `sample_weight`를 보지 않으므로, 행을 지우면 정렬 효과와
정규화 효과가 섞인다. 노트북 2절이 창마다 arm 간 학습 행 수가 같은지 직접 검사한다.

**과학 판정 ㉜ — 두 질문 모두 우위 확정이다.**

| 질문 | 비교 | Δ 평균 | 부호 | 판정 |
|------|------|--------|------|------|
| 1. 정렬이 보정 없이 몫을 가져오는가 | `C1 = A+none − full+none` | **+0.010191** (문턱의 2.83배) | 9/9 | 우위 확정 |
| 2. 정렬 후에도 보정이 값을 하는가 | `C2 = A+bias − A+none` | **+0.010161** (문턱의 2.82배) | 9/9 | 우위 확정 |
| 3. 비채점 구간을 얼마나 망가뜨리는가 | 진단 4 | NMAE +192.3% · 반사실 total −0.023529 | — | 기록 (판정 안 함) |

**예고한 "정렬이 보정의 몫을 흡수한다"는 결말이 아니었다.** 정렬 뒤에도 보정이 거의 같은 크기를
더 가져간다. 진단 3이 같은 것을 다른 각도에서 말한다 — 계단을 모르는 `bias_mae`를 정렬 뒤에
재fit하면 `b`가 82% 줄고(`|b_A| / |b_full|` 평균 0.184) 여섯 창 중 넷에서 부호까지 뒤집힌다.
06 5.5절의 서사("원인은 평가 행 필터")가 유지된다는 뜻이며, 만약 `b`가 그대로 남았다면 서사를
다시 써야 했다.

**운영 판정 ㉝ — 그런데도 전환하지 않는다.** fold별로 정확히 성립하는 항등식
`C3(A) = C1 + C2 − C5`(최대 오차 `0.00e+00`)가 요구 수준을 정한다. `C5`(M6 보정의 몫)가
`+0.024522`이므로 파이프라인을 바꾸려면 `C1 + C2 > 0.028122`인데 실측은 `+0.020352`로
**미달했다(여유 −0.007770)**. `C3(A)` 평균은 `−0.004170`, 부호 2/9라 조건 ②③④가 모두 실패한다.
`B`도 `C3` `+0.000554` · 부호 3/9로 게이트를 넘지 못했다. 두 arm 모두 탈락이므로 arm 선택
규칙까지 가지 않았다 — **작업 모델은 `full`(정렬 없음) + `bias_metric` 그대로다.**

**시드 잡음 바닥을 처음 쟀다.** 창 3 × arm 2 × 시드 3 = 12회 학습으로 `sigma_seed = 0.001741`,
순위 문턱 `0.0036`의 **0.48배**다. 문턱이 시드 재현성보다 엄격한 눈금이라는 뜻이며, `A`·`B`를
동급 후보로 둔 절차가 갖는 max-of-2 낙관 편향 기댓값 `+0.000982`(`0.564 × sigma_seed`)를
㉝ 조건 ④로 승격해 함께 실었다.

**M7 뒤로 M4·M5가 아니라 M8이 온다.** 정렬은 기각됐지만 M3(`lgbm_pooled`)과 M6(`bias_metric`)은
채택된 상태이고, 두 개선을 합치면 F0에서 `0.592485 → 0.629675`(제출한 S2 대비 **+0.037190**,
문턱의 10.3배)다. 그런데 `train.py`·`inference.py`는 여전히 RandomForest 전용이라 **제출물이
M0 세대에 멈춰 있다.** 새 실험을 더 얹기 전에 이미 확정 판정을 받은 것을 배송한다.

**M8 블록 1 (2026-08-04).** `PooledBundle`과 `train.py --model-type lgbm_pooled`로 모델 쪽
길을 열었다. `run_window_pooled()`는 노트북 15·16·17의 판정 근거를 전부 떠받치므로 **고치지
않고** 같은 계산을 다시 적었고, 두 경로가 갈라지지 않는 것은 테스트가 예측을 직접 대조해
막는다. 실제 데이터에서 두 경로 예측 차이 `0.000e+00` · 무보정 F0 `0.605139` 일치.

**M8 블록 2 (2026-08-05).** `train.py --calibration bias_metric`을 붙였다. `b`는 전체 학습 창
내부 `inner_oof_blocks(4)` OOF에서만 fit하며, 그 절차는 **`run_window_pooled()`를 그대로
호출**해서 얻는다 — 블록 1이 코드를 중복해야 했던 이유(2025 test 구간이 labels 프레임에
없다)가 inner OOF에는 없기 때문이다. 게이트 통과: fold 경로와 제출 경로가 보정 전후 모두
예측 차이 `0.000e+00`, F0 total **`0.629675`**로 노트북 17 기록과 일치한다.

**그리고 그리드에 대해 예상과 다른 것이 나왔다.** 게이트가 쓴 창(**F0의 학습 창
`W_2022_2023`**, 2년)에서 최적 `b = +0.056`으로 **`BIAS_GRID` 상한에 잘리지 않았다** —
노트북 16이 여섯 창 중 넷에서 관찰한 잘림이 이 창에서는 일어나지 않는다. 그런데 확장
그리드(`±0.12`)를 나란히 fit해 보니 `b = +0.082`가 OOF에서 `+0.000882` 더 높다.
목적함수가 **단봉이 아니기** 때문이다(확장 그리드 위 국소 최대 16개, 좁은 최적보다 나은
구간 `+0.071 ~ +0.094`).

> **`clipped = False`를 "그리드가 충분했다"로 읽으면 안 된다.** FICR이 계단 함수라 목적함수는
> 조각별로 평평하고 봉우리가 여럿이다. 경계에 앉지 않아도 그리드 밖에 더 높은 봉우리가
> 있을 수 있다. 이것이 확장 그리드를 **적용하지 않고 기록만 하는** 설계가 실제로 벌어들인 것이다.

**M8 블록 3 (2026-08-05).** CLI로 제출물 두 장을 만들었다 — `S3`(`lgbm_pooled` +
`bias_metric`)와 `S4`(무보정)이며, 학습 창은 **라벨 전 구간 2022-01-01 01:00 ~ 2025-01-01
00:00(26,304행)**이다. 게이트 창보다 1년 길다. 노트북 18이 검수하고 게이트 19종을 통과했다.

**여기서 잘림이 돌아왔다.** 3년 창의 최적 `b = +0.060`으로 **좁은 그리드 상한에 앉았고**
(확장 그리드는 `+0.068`), 이것은 노트북 16이 경고한 고전적인 경우다. 즉 **두 창이 반대
방향에서 같은 결론을 낸다** — 2년 창은 "잘리지 않았는데 밖에 더 좋은 점이 있다"로,
3년 창은 "잘렸다"로. 제출에 적용한 `+0.060`은 데이터가 고른 값이 아니라 **그리드가 고른
값**이며, 이 사실이 metadata·ledger·노트북 18에 함께 기록돼 있다(설계서 06 5.4절 표).

적용은 좁은 그리드다. 확장 값을 제출에 쓰는 것은 **결과를 보고 그리드를 넓히는 것**이라
사전 등록을 무의미하게 만들고(노트북 16 10-2절 ①), `+0.000882`·`+0.001011`은 fit한 그
데이터에서의 값이라 표본 밖에서 남는다는 근거가 없다. **Public 결과로 그리드 폭을 정하는
것은 더 나쁘다.** 다음 작업은 그리드를 넓혀 **아홉 fold를 다시 판정하는 것**이며, 위 두 줄이
그 작업의 근거다.

**M9 (2026-08-05, 노트북 19). 그 재판정이 끝났고 답은 `narrow` 유지다.** 채택 조건 A~E는
[설계서 07](07-calibration-grid-rejudgment.md) 4절에 **결과 이전에** 등록됐고, 실행 결과
**A(재현)·E(OOF 분할 민감도)는 통과, B·C·D는 실패**다. 학습 24회 374초, 그리드 비교 자체는
추가 학습 0회다.

| | 실측 | 조건 |
|---|------|------|
| 재현 게이트 | 아홉 fold가 노트북 16과 6자리 절대차 `0.0` | **A 통과** |
| `Δ(total)` 부호 | 양수 **4/9** · 창 단위 **2/6** | **B 실패** |
| `Δ(total)` 평균 | **`-0.001493`** = 문턱의 **-0.41배** | **C 실패** |
| `Δ(1-NMAE)` | 아홉 fold **전부 음수** | **D 실패** |
| 두 OOF 범위 | B·C·D가 모두 실패로 일치 | **E 통과** |

**넓힌 구간이 fit 데이터에서 가져온 것은 표본 밖에서 남지 않았고 부호를 바꿔 돌아왔다.**
여섯 창의 fit 간격 평균은 `+0.003895`(문턱의 1.08배)인데 fold에서 남은 것은 `-0.001493`이고,
**fit에서 가장 크게 당긴 `W_2024`(`+0.010815`)가 fold에서 가장 크게 잃었다**(F6 `-0.006769`).
`clipped = False`를 충분성의 근거로 쓰지 말라는 위 인용 블록도 확정됐다 — 목적함수의 국소
최대가 **여섯 창 전부에서** 11~18개로, 게이트 창의 특이성이 아니라 계단 목적함수의 구조적
성질이다.

따라서 `APPLIED_BIAS_GRID`는 `"narrow"` 그대로이고, `train.py`에 `--bias-grid`를 추가하지
않으며 S5도 만들지 않는다(조건 미통과 시 제출하지 않는다는 사전 등록). **보정 방향은 이
판정으로 닫는다** — M6→M7→M8→M9로 이어진 계열이 끝났고 그리드를 다시 만지지 않는다.
남은 날은 M4·M5에 쓴다.

**M4 설계 (2026-08-05, [설계서 08](08-physical-spatial-features.md)). 노트북 20은 아직 없다.**
그 자리로 돌아온 M4를 arm 셋으로 묶어 사전 등록했다 — `P1a`(전단지수·hub-height 117 m) ·
`P1b`(공기밀도·풍력밀도) · `P1c`(source spread). 고정하는 것은 `lgbm_pooled` ·
`spatial_idw2_all_group` · seed 42 · `bias_metric`(narrow)이고 **고르는 것은 피처뿐**이다.

**이 설계의 전제가 M9와 다르다.** 보정은 파라미터 하나를 옮기는 문제였지만, **P1은 새 정보를
한 바이트도 넣지 않는다** — `ρ`는 이미 있는 `sp`·`2t`·`q`의 함수이고 spread는 이미 있는 두
컬럼의 차다. 그래서 기대 효과의 상한이 **"트리가 스스로 만들지 못하는 형태"(곱·비·차)의
크기**로 미리 묶이며, `v³` 같은 단조 변환은 정확히 0을 더한다. 5.2절 표를 실측으로 깎은 것과
이 전제가 M4 범위를 arm 셋·새 컬럼 71개로 묶는 근거다.

채택 조건은 A~F 여섯이며(설계서 08 6절) M9의 A~E에 **조건 D(다중 비교 보정)** 가 새로 붙는다.
노트북 17이 잰 `σ_seed = 0.001741`에 `E[max of 3] = 0.8463`을 곱한 **`+0.001473`** 을 1위 arm의
`Δ` 평균에서 빼고 문턱을 판정한다 — 순위 문턱 `0.0036`의 **41%** 라 arm을 넷으로 늘리면
문턱의 절반이 편향으로 사라진다. M7 Decision Box ㉝ 조건 ④(`K=2`, `+0.000982`)의 확장이다.

**예상은 세 arm 모두 기각(셋째 칸)이고**, 그 예상을 반증하는 결과가 무엇인지까지 설계서 08
6절에 적어 뒀다. 계산 비용은 학습 96~120회 · 약 26~33분(로컬 22코어 · GPU 불필요)이다.

**M2 이후의 채점 조건 (2026-07-27 추가).** M2부터 후보 수가 수십 개로 늘어나므로
채점 fold를 먼저 고정한다. `src/baram/folds.py`의 **F0~F8 아홉 fold**를 쓰고 판정은
설계서 06 5.4절 규칙을 따른다. 노트북 14가 2024만 검증하는 fold 세트는 "부호 전부 일치"라는
가짜 확신을 발급한다는 것을 실측으로 보였으므로, **검증 연도 둘 이상을 덮지 않는 부호
일치는 근거로 쓰지 않는다.** 역방향 fold(F6·F8)는 순위 탐침으로만 쓰고 점수 수준은 쓰지 않는다.

### 7.2 최종 후보 선택 규칙

최종 제출은 Public 최고 점수만으로 고르지 않는다.

| 조건 | 선택 기준 |
|------|-----------|
| local total score 개선 | fold 평균과 그룹별 최소 점수가 함께 개선되어야 함 |
| FICR 개선 | 1-NMAE가 과도하게 악화되면 제외 |
| Group 3 개선 | Group 1/2를 크게 희생하면 별도 ensemble 후보 |
| Public 개선 | local 악화와 동반되면 과적합 후보로 보류 |
| 보정 적용 | fold 내부 OOF로 fit한 보정만 허용 |

---

## 8. 발표·Short Research Paper 구조

첨부한 3조 Short Research Paper의 장점을 그대로 가져와 발표 PDF도 "모델 자랑"보다 "문제 해결 서사"로 만든다.

| 발표 섹션 | 내용 | 대응 평가 항목 |
|-----------|------|----------------|
| 1. 문제 이해 | 풍력 예측이 어려운 이유, D-1 13/14시 사용 가능성, FICR 구조 | 과제 이해도 |
| 2. 데이터 진단 | LDAPS/GFS grid, SCADA, label availability, Group 3 결측, capacity | 과제 이해도, 문제 해결력 |
| 3. Baseline 재현 | 공식 RandomForest baseline과 한계 | 기술 우수성 |
| 4. Feature Engineering | grid stats, wind physics, hub-height, SCADA power curve | 기술 우수성 |
| 5. Validation | time split, Group 3 focus, metric reproduction | 문제 해결력 |
| 6. Model & Ensemble | GBM, pooled/group models, calibration | 기술 우수성 |
| 7. 정산금 관점 | 6%/8% 구간별 error 관리, FICR 개선 | 적용 가능성 |
| 8. 재현성과 운영 | train/inference 분리, seed, commit, submission ledger | 적용 가능성 |
| 9. 한계와 후속 연구 | 외부 데이터 보류, SCADA 평가 미제공, 지형 proxy 한계 | 발표 완성도 |

발표의 핵심 문장은 다음으로 둔다.

> "우리는 단순 평균오차 최소화가 아니라, 예보 사용 가능 시각을 지키는 기상 후처리와 정산 구간 보정을 결합해 Private 점수와 실무 적용 가능성을 함께 최적화했다."

---

## 9. 다음 한 작업

R3 원칙상 다음 작업은 하나만 고른다.

권장 다음 작업:

1. `src/baram/metrics.py`와 `01_metric_reproduction.ipynb`를 먼저 만든다.
2. 공식 `평가_산식 코드.ipynb`와 동일한 total score, 1-NMAE, FICR 결과를 train holdout에서 재현한다.
3. 이후 baseline RandomForest를 `.py` train/inference 구조로 분리한다.

이 순서가 좋은 이유는 metric이 먼저 잠겨야 baseline 개선이 실제 점수 개선인지 판단할 수 있기 때문이다.

---

## 10. 결정 로그

| 날짜 | 결정 | 이유 |
|------|------|------|
| 2026-07-06 | 공식 평가 코드를 기준 산식으로 승격 | `metric(answer_df, pred_df)` 코드가 공개됨 |
| 2026-07-06 | forecast lead는 공식 파일의 `data_available_kst_dtm` 기준 12~35시간으로 사용 | 실제 파일 audit 결과와 data description이 일치 |
| 2026-07-06 | baseline은 제출 smoke 기준선으로만 사용 | validation과 metric-aware 보정이 없음 |
| 2026-07-06 | 3조 노트북의 Decision Box 구조를 BARAM 분석 노트북 표준으로 채택 | 설계 선택과 검증 근거를 발표 자료로 재사용하기 좋음 |
| 2026-07-06 | 첫 구현 작업은 metric reproduction으로 제한 | 모델보다 평가 재현이 후속 실험의 기준선이기 때문 |
| 2026-07-27 | M6 보정 후보를 6종으로 사전 등록하고 목적함수를 `total_score`로 고정 | 보정은 함수 형태 × 목적함수 × 그리드 폭으로 후보가 곱으로 불어난다. FICR 단독 최대화는 7.2절 규칙을 목적함수 단계에서 위반한다 (노트북 16 Decision Box ㉗·㉘) |
| 2026-07-27 | M6 채택 조건을 결과 이전에 등록하고 "잠정 채택"을 채택으로 보지 않기로 함 | 계단 지표에서 사후에 규칙을 고르면 거의 항상 "무언가는 개선됐다"고 말할 수 있다. 보정은 상시 변환이라 되돌리기 비용이 피처와 다르다 (노트북 16 Decision Box ㉙) |
| 2026-07-27 | 실행 전 노트북을 `notebooks/pending_execution.txt` 등록제로 머지 허용 | 학습 30회짜리 랩은 코드 완성 시점과 실행 시점이 다르다. 게이트를 없애는 대신 면제 대상을 코드 리뷰에 드러내고, 실행 후 등록이 남아 있으면 실패시켜 목록이 낡지 않게 했다 |
| 2026-07-28 | M6 `bias_metric` 채택. 우위 확정 넷 중 1·2위가 구분되지 않아 **파라미터가 적은 쪽**으로 정함 | 간격 0.000028은 문턱의 0.008배다. 성적으로 고를 수 없을 때 단순성으로 고른다 (노트북 16 10절) |
| 2026-07-28 | `b`가 그리드 상한에 잘렸음을 확인하고도 **그리드를 넓히지 않고 그대로 판정** | 결과를 보고 그리드를 넓히면 사전 등록(㉘)이 무의미해지고 판정이 사후 조정의 산물이 된다. 재측정은 별도 노트북으로 분리한다 (노트북 16 10-2절 ①) |
| 2026-07-28 | M7(채점 대상 정렬 학습)을 신설해 **M4·M5보다 앞에 둠** | 보정 Δ의 80%가 계단이 아니라 평가 행 필터(`실측 ≥ 설비용량 × 10%`)가 만든 체계적 과소예측에서 왔다. 증상을 상수로 덮기 전에 원인을 본다 (노트북 16 10-2절 ②) |
