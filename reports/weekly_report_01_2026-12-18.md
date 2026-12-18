# K-ARPA-H 신질환 연구 발굴 주간 보고 #1

**2026년 12월 18일** | MIMIC-IV · eICU-CRD 기반 후속 논문 발굴

---

## 1. 이번 주 핵심 결론

관련 선행연구를 조사한 결과, 단순한 AKI 표현형 군집화, 신기능 회복 패턴 분류, 새로운 AKI 예측 모델 개발은 이미 경쟁 연구가 상당히 많습니다. 세 방향 모두 MIMIC·eICU 두 데이터베이스에서 이미 발표되었거나 외부 검증까지 끝난 논문이 있어, 같은 틀로는 신규성을 주장하기 어렵습니다.

이번 주에는 **크레아티닌(SCr)과 칼륨(K⁺)을 함께 모니터링하는 것이 신기능 악화의 조기 감지에 실질적으로 얼마나 유용한지를 정량적으로 규명하는 연구**를 우선 후보로 선정했습니다. 칼륨은 신기능 악화 시 가장 먼저 변하는 전해질 중 하나임에도, AKI 조기 감지 관점에서 SCr와 함께 체계적으로 평가한 연구는 찾지 못했습니다.

이 연구는 현재 과제의 AI 연구뿐만 아니라, **크레아티닌·칼륨 측정 센서 개발의 학술적 근거**(필요 측정 주기, 요구 정밀도, 기대 선행 시간)로도 활용할 수 있다는 점에서 가치가 있습니다.

| 연구 후보 | 잠재 임팩트 | 실험 용이성 | 판단 |
|---|---|---|---|
| 크레아티닌·칼륨의 시간적 변화와 복합 모니터링의 추가 가치 | 높음 | 높음 | **1순위 검증** |
| 검사 주기에 따른 AKI 발생 라벨 및 조기 감지 성능 왜곡 | 중상 | 높음 | 차별성 추가 검토 |
| 일반적인 AKI 환자 하위 표현형 군집화 | 중간 | 높음 | 현 단계 보류 |

---

## 2. 선행연구 조사 요약

### 2-1. AKI 하위 표현형 군집화 — 경쟁 포화

| 연구 | 데이터 | 방법 | 비고 |
|---|---|---|---|
| ICU AKI 전해질 기반 군집화 | eICU-CRD, 15,838명 | K-medoids, 진단 후 24h 첫 전해질값 | 3개 아형, 정상 전해질군이 최저 사망률 [1] |
| ICU 획득 AKI 전해질 군집화 | MIMIC-IV, 38,141명 | K-medoids | 위 연구의 MIMIC 판 [1] |
| 심혈관질환 중환자 AKI 아형 | MIMIC-III | 잠재계층분석(LCA) | Class 3이 Stage 2 중심, 사망률 높음 [2] |
| 패혈증 연관 AKI, 투석 요구 AKI 아형 | 다기관 | 비지도 군집화 | 아형별 예후 예측인자 보고 [3] |

전해질을 이용한 군집화조차 eICU와 MIMIC-IV 양쪽에서 이미 발표되어 있습니다. 단순 군집화는 "무엇이 다른가"보다 "그래서 임상에서 무엇이 달라지는가"를 보여주지 않으면 채택되기 어렵습니다.

### 2-2. 신기능 회복 패턴 분류 — 외부 검증까지 완료

| 연구 | 데이터 | 핵심 내용 |
|---|---|---|
| Takkavatakarn 등, Critical Care 2024 | 패혈증 AKI 4,197명, eICU 외부검증 | ICU 입실 96시간 SCr 궤적의 잠재계층혼합모형, 8개 궤적 클래스 [4] |
| Bhatraju 등, Critical Care 2016 | 외상 ICU·내외과 ICU 각 약 1,900명 | 회복형(resolving) vs 비회복형, 입원 전 기저 SCr 없이 분류 가능 [5] |
| 지속성 AKI 3분류 연구 | 대규모 병원 코호트 | 급속 회복·지속+회복·지속+비회복, 비회복군 위험 약 5배 [6] |
| TAKI 모델 | ICU | 연속 SCr 변동성 기반 궤적 아형, 최대 KDIGO 점수보다 사망률과 강한 연관 [7] |

궤적 기반 회복 패턴은 이미 "KDIGO 단계 이상의 예후 정보가 있는가"라는 질문까지 다뤄졌습니다. 우리가 추가로 할 말이 많지 않습니다.

### 2-3. 새로운 AKI 예측 모델 — 벤치마크가 너무 높음

Tomašev 등(Nature 2019)이 48시간 전 AKI 예측을 대규모 EHR로 보인 이후, MIMIC·eICU 기반 예측 모델은 매년 다수 발표되고 있습니다 [8]. 고칼륨혈증 예측 역시 MIMIC과 eICU를 모두 써서 일반화 가능성과 해석 가능성까지 평가한 연구가 있습니다 [9]. 성능 수치 경쟁으로는 차별화가 어렵습니다.

### 2-4. 연구 공백 — 크레아티닌·칼륨 복합 모니터링

- Lombardi 등(2022)은 전해질 이상이 신손상에 **선행하는 바이오마커**일 수 있다고 제안하면서, 혈청 칼륨과 AKI의 관계는 "아직 충분히 연구되지 않았고 대부분의 근거가 ICU에서 나온다"고 명시했습니다 [10].
- Kwak 등의 고칼륨혈증 예측 연구는 "AKI 선행 → 고칼륨혈증 발생" 시나리오만 다뤘고, 반대 방향(칼륨 변화가 SCr 상승보다 먼저 신기능 악화를 알리는가)은 검증하지 않았습니다 [9].
- 입원 시 칼륨과 AKI 환자 생존의 U자형 관계는 보고되었으나, 이는 예후 연구이지 조기 감지 연구가 아닙니다 [11].
- 검색 범위에서 **SCr와 K⁺의 궤적을 함께 모델링해 조기 감지의 추가 가치(incremental value)를 정량화한 연구는 없었습니다.**

---

## 3. 1순위 후보 상세: 크레아티닌·칼륨 복합 모니터링의 추가 가치

### 3-1. 연구 질문과 가설

- **주 질문**: ICU 환자에서 SCr 단독 모니터링 대비, SCr+K⁺ 복합 모니터링은 KDIGO AKI 발생(또는 Stage 진행)을 얼마나 더 일찍, 얼마나 더 정확히 감지하는가?
- **가설 1**: K⁺ 수준·변화율을 추가하면 6·12·24시간 선행 예측의 AUPRC가 유의하게 개선된다.
- **가설 2**: 복합 모니터링은 KDIGO 기준 충족 시점 대비 **경보 선행 시간(lead time)**을 수 시간 단위로 앞당긴다.
- **가설 3**: 추가 가치는 측정 주기가 짧을수록 커진다(센서 개발의 정량적 근거).

### 3-2. 설계 초안

| 항목 | 내용 |
|---|---|
| 개발 코호트 | MIMIC-IV v3.1 ICU 성인, 입실 시 ESRD·RRT 제외, SCr 2회 이상 측정 |
| 외부 검증 | eICU-CRD (다기관, 검사 주기 분포가 달라 일반화 검증에 적합) |
| 라벨 | KDIGO SCr 기준(48h +0.3 mg/dL 또는 7일 1.5배). 기존 파이프라인의 KDIGO 판정 로직 재사용 |
| 비교군 | (A) SCr 단독 피처 vs (B) SCr+K⁺ 피처 vs (C) SCr+K⁺+전체 전해질(상한선 확인용) |
| 피처 | 최근값, 기저 대비 변화량, 시간당 기울기, 마지막 측정 후 경과시간, 측정 횟수 |
| 모델 | 로지스틱 회귀(해석용) + GBM(성능용). 동일 시점·동일 환자에 두 모델 비교 |
| 1차 지표 | ΔAUPRC, ΔAUROC(DeLong), NRI/IDI |
| 2차 지표 | 경보 선행 시간 중앙값, 민감도 고정 시 오경보율, 결정곡선분석(DCA) |
| 민감도 분석 | K⁺ 치료(인슐린·칼슘·양이온교환수지·RRT) 제외, ACEi/ARB/K⁺ 보존 이뇨제 층화, 측정 주기별 층화 |

### 3-3. 센서 개발 근거로의 연결

- 측정 주기를 1·2·4·6·12시간으로 인위적으로 다운샘플링했을 때 추가 가치가 어떻게 변하는지 곡선으로 제시 → **센서가 목표로 해야 할 최소 측정 주기**를 수치로 제안.
- 검사 오차를 가상 주입했을 때 성능 저하 지점 → **요구 측정 정밀도**를 제안.
- 2024~2025년 웨어러블 신장 바이오센서 리뷰는 "검출 자체보다 센서값을 임상 신기능 지표와 신뢰성 있게 연결하는 것"을 주 장애물로 지목합니다 [12]. EU KERMIT 과제는 땀 기반 크레아티닌·시스타틴 C 패치를 개발 중이며, 칼륨 포함 여부는 확인되지 않았습니다 [13]. 크레아티닌과 칼륨을 동시에 측정하는 상용 웨어러블은 확인되지 않아, 복합 측정의 임상적 가치를 먼저 보이는 연구가 선행 근거가 됩니다.

### 3-4. 현 파이프라인과의 연계 (실험 용이성 근거)

- `config/feature_definitions.py`에 칼륨 itemid(50971, 52610)가 이미 정의되어 있어 추출 코드 수정이 거의 없음.
- `build_prompt_dataset_v11_Prognosis.py`에 KDIGO 근거 계산 및 창 내 KDIGO 발생 시점 탐색 함수가 구현되어 있어 라벨 생성 재사용 가능.
- 기존 코호트 추출(`generate_kidney_cohort.py`) 결과에서 시계열만 추가 집계하면 1차 실험 가능.

---

## 4. 2순위 후보: 검사 주기에 따른 AKI 라벨·조기 감지 성능 왜곡

### 4-1. 선행연구

- 2024년 역사적 코호트 연구는 입원 중 SCr 검사 빈도가 AKI 식별과 병기 판정을 바꾸며, 검사 지연으로 기준을 못 채운 환자도 실제로는 AKI였을 수 있다고 보고했습니다 [14].
- 시뮬레이션 연구는 반대로 검사 빈도가 높을수록 검사·생물학적 변동이 누적되어 **위양성 AKI 진단**이 늘 수 있음을 보였습니다 [15].
- CRIC 연구진은 AKI 생존자가 더 자주 검사를 받아 AKI와 이후 신기능 저하의 연관이 과대평가될 수 있다는 확인 편향(ascertainment bias)을 지적했습니다 [16].

### 4-2. 차별화 포인트 (추가 검토 필요)

- 기존 연구는 "검사 빈도가 라벨을 바꾼다"까지만 보였습니다. 우리는 MIMIC-IV에서 SCr를 체계적으로 다운샘플링해 **(a) 라벨 손실률, (b) 예측 모델 성능의 허위 상승 폭**을 동시에 정량화하고, eICU의 실제 검사 주기 분포로 재현하는 설계가 가능합니다.
- 이 결과는 1순위 연구의 "측정 주기 vs 추가 가치" 분석과 직접 이어지므로, 별도 논문보다 **1순위 논문의 핵심 분석 또는 후속 논문**으로 묶는 편이 효율적일 수 있습니다. 다음 주에 분리·통합 여부를 결정합니다.

---

## 5. 보류: 일반적인 AKI 하위 표현형 군집화

eICU·MIMIC-IV 양쪽에 전해질 기반 K-medoids 군집화가 이미 있고, 궤적 기반 LCA도 외부 검증까지 마쳤습니다. 군집 결과가 치료 반응이나 센서 기반 모니터링 전략과 연결되지 않는 한 신규성이 부족하다고 판단해 현 단계에서는 보류합니다. 1순위 연구에서 "칼륨 반응형 vs 비반응형" 아형이 관찰되면 그때 재검토합니다.

---

## 6. 다음 주 계획 (12/22 ~ 12/26)

1. **코호트 정의서 확정**: 포함·제외 기준, 기저 SCr 정의(입실 전 7일 최솟값 vs 입실 첫 값), 검열 규칙.
2. **라벨 생성**: 기존 KDIGO 로직으로 MIMIC-IV ICU 전체 AKI 발생 시점 테이블 생성, 발생률·Stage 분포 확인.
3. **기초 실험(A vs B)**: 로지스틱 회귀로 6·12·24시간 선행 예측 AUPRC 비교. 효과 크기가 보이는지 1차 판단.
4. **문헌표 보강**: PubMed·Google Scholar에서 "potassium AND acute kidney injury AND early detection" 계열 체계적 재검색, 누락 경쟁 연구 확인.
5. **eICU 접근 점검**: PhysioNet 자격 및 칼륨·SCr 측정 밀도 확인(eICU는 검사 간격이 길어 피처 결측 처리 설계 필요).

---

## 7. 리스크와 이슈

| 리스크 | 영향 | 대응 |
|---|---|---|
| 칼륨 치료(인슐린·RRT 등)로 인한 라벨 누출 | 추가 가치 과대평가 | 치료 시점 이후 K⁺ 피처 마스킹, 치료군 제외 민감도 분석 |
| SCr 자체의 한계(수액 과부하, 패혈증 생성 감소, 근육 소실) [7] | 라벨 노이즈 | 소변량 기준 보조 라벨, 체중·수액 균형 보정 |
| eICU의 검사 간격 차이 | 외부 검증 성능 저하 | 측정 주기 층화 분석으로 오히려 가설 3 검증에 활용 |
| 효과 크기가 작을 가능성 | 논문 임팩트 저하 | 선행 시간·DCA 등 임상 효용 지표를 1차 지표에 포함 |
| 검색에서 누락된 경쟁 연구 | 신규성 상실 | 다음 주 체계적 재검색 후 재판단 |

---

## 참고문헌

1. Electrolyte-based K-medoids subtyping of ICU AKI (eICU-CRD 15,838명; MIMIC-IV 38,141명). https://www.mdpi.com/2077-0383/14/21/7623 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC12099402
2. Latent class analysis-derived AKI subphenotypes in critically ill cardiovascular patients (MIMIC-III). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8991678/
3. Unsupervised clustering of dialysis-requiring sepsis-associated AKI. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10101673/
4. Takkavatakarn K, et al. Machine learning derived serum creatinine trajectories in AKI in critically ill patients with sepsis. Crit Care. 2024. https://doi.org/10.1186/s13054-024-04935-x
5. Bhatraju PK, et al. Acute kidney injury subphenotypes based on creatinine trajectory identifies patients at increased risk of death. Crit Care. 2016. https://doi.org/10.1186/s13054-016-1546-4
6. Persistent AKI with/without renal recovery and long-term outcomes. https://pmc.ncbi.nlm.nih.gov/articles/PMC8655552
7. TAKI: trajectory-based AKI subtyping from serial creatinine variability. https://pmc.ncbi.nlm.nih.gov/articles/PMC7444813
8. Tomašev N, et al. A clinically applicable approach to continuous prediction of future acute kidney injury. Nature. 2019;572:116–119. https://doi.org/10.1038/s41586-019-1390-1
9. Kwak GH, et al. Predicting Hyperkalemia in the ICU and Evaluation of Generalizability and Interpretability (MIMIC, eICU). arXiv:2101.06443. https://arxiv.org/abs/2101.06443
10. Lombardi G, et al. Serum potassium disorders and acute kidney injury in hospitalized patients. Kidney Blood Press Res. 2022. https://doaj.org/article/5963c7b841fc4ef6b8ef86683a887bbb
11. Admission sodium/potassium and survival in AKI (MIMIC-III). BMC Nephrol. 2019;20:311. https://doi.org/10.1186/s12882-019-1505-9
12. Wearable biosensors for kidney monitoring: review. Biosensors (MDPI). https://www.mdpi.com/2079-6374/16/5/287 ; wearables in CKD review https://pmc.ncbi.nlm.nih.gov/articles/PMC9919296
13. KERMIT project (EU CORDIS): sweat-based creatinine/cystatin C/urea patch. https://cordis.europa.eu/project/id/101115504/reporting
14. Effects of inpatient creatinine testing frequency on AKI identification and staging. Int J Clin Pharm. 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC11133048
15. False-positive AKI diagnosis from laboratory and biologic creatinine variability (simulation). https://pmc.ncbi.nlm.nih.gov/articles/PMC4594067
16. CRIC Study: ascertainment bias in AKI and subsequent kidney function decline. https://pmc.ncbi.nlm.nih.gov/articles/PMC4618709

> 참고: 본 문헌표는 1차 웹 검색 결과로 작성했으며, 각 논문의 효과 크기는 전문 확인 후 다음 보고에서 보강합니다.
