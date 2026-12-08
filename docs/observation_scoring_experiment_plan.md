# 관측 점수만 바꾸는 B3·B4 대조 실험 계획서

작성일: 2026-12-04 (한국 시간)  
기준 코드: `1fec36f4c41ad7087d72fe316c2ec15a06eb3170`  
대상: 11월 30일 논문 010판의 고정 3DGS 후속 실험  
상태: **실험 코드 및 CPU 검증 완료. 실제 장면의 새 색 오차·피복률·GPU 성능은 미측정.**

## 1. 목적과 현재 근거

질문은 “동일한 RGB-D 입력, 동일한 분할셀, 동일한 렌더러에서 관측 순위를 바꾸면 색 오차가 줄어드는가?”이다. 거리·신뢰도·법선 방향 항이 선택 단위 B3/B4와 어떻게 상호작용하는지도 함께 확인한다. **점수식이 구현되어 있다는 사실과 실제 관측 품질을 잘 예측한다는 사실은 구별한다.**

010판에 사용된 기존 원자료에서 다음 수치를 확인했다. 새 코드를 실행해서 얻은 결과가 아니다.

| 평가 사진 | 기존 고정 3DGS 공통 MAE B3 | 기존 공통 MAE B4 | 기존 B3 대비 B4 감소율 |
|---|---:|---:|---:|
| 사무실 0250 | 19.8263133892 | 15.4445951762 | +22.1005192798% |
| 사무실 0255 | 23.2864728605 | 26.8318270075 | −15.2249512768% |
| 테라스 0283 | 12.8175731820 | 14.9540995144 | −16.6687273954% |

양수는 B4의 색 오차 감소다. 전체 13사진의 **장소 균등 평균**은 기존 기록에서 1.1916969200%다. 이 값이나 위의 세 행은 새 점수의 예상 성능으로 사용하지 않는다. 원자료는 [010판](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/docs/VP3_thesis-draft-20261127-010/thesis_draft.md)과 [13사진 replay CSV](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP3_eth3d-13-replay-20261127-001/per_target.csv)다.

같은 사무실에서도 개선 방향이 반대이므로 전체 평균만 높이는 것을 성공으로 삼지 않는다. 각 사진·각 장소·각 방법의 절대 오차와 감소율을 모두 보고한다. RGB MAE는 목표 영상과의 일치도이며, 정답 관측 ID가 주어진 분류 정확도가 아니다.

## 2. 기존 실험과의 중복 및 이번 실험의 차이

상세 근거, 기존 실행 ID, 고정 커밋 링크는 [기존 실험 감사](observation_scoring_prior_audit.md)에 정리했다.

| 기존 작업 | 중복되는 요소 | 이번 실험에서 분리하는 요소 |
|---|---|---|
| `render_patches.py`의 distance/angle/combined | 거리와 광선 방향 비용 | 기존 CLI는 새 점수를 B4에만 적용했다. 여기서는 동일 배열을 B3/B4 양쪽에 준다. |
| `render_patch_priority.py` | 거리+신뢰도+법선 점수 | 기존 코드는 가시성 법선과 깊이 대역 합성도 바꾼다. 여기서는 점수의 세 항만 가져온다. |
| `endpoint_confidence.py` | 신뢰도 원시값/백분위 진단 | 입력 끝점의 사후 진단을 실제 평가 사진의 점수 요인 검증과 구별한다. |
| 바닥 RGB 분할·면적 투영 실험 | 분할과 표본의 지지 영역 | 이번에는 기존 VP1 테이블을 그대로 읽고 해시를 검사한다. |
| 010판의 동일 거리 B3/B4 실험 | 선택 단위 비교 | 이번에는 점수 효과, 선택 단위 효과, 두 효과의 상호작용을 따로 계산한다. |

새 기여를 “신뢰도나 각도를 처음 사용하는 방법”으로 설명하면 기존 구현과 중복된다. 주장 가능한 차이는 **통제 조건을 유지한 동일 점수 B3/B4 비교와 장면을 분리한 요인 분석**이다. 실제 개선 주장은 새 측정이 완료된 뒤에만 판단한다.

## 3. 구현 파일과 재사용 경계

| 파일 | 역할 |
|---|---|
| [`render_patch_priority.py`](../experiments/VP2_render/render_patch_priority.py) | 기존 `patch_score()`의 산술 순서를 유지하면서 `patch_score_components()`를 추출한 최소 수정 |
| [`observation_scoring.py`](../experiments/VP2_render/observation_scoring.py) | 원본 패치 점수 계산, B3/B4 공통 전달, 기존 VP2 형식 저장 |
| [`evaluate_observation_scores.py`](../experiments/VP3_evaluation/evaluate_observation_scores.py) | 입력·선택·렌더 설정 검증, 동일 마스크 지표, 요인 효과 계산 |
| [`run_observation_score_study.py`](../experiments/VP3_evaluation/run_observation_score_study.py) | 사전 검사 → 개발 실행 → 정책 잠금 → 평가 실행 및 장소 균등 집계 |
| [`observation_score_ablation.json`](../experiments/VP3_evaluation/configs/observation_score_ablation.json) | 장소 분할, 실제 사진 ID, VP1/VP0 경로·해시, 8조건, 결정 규칙 |
| `tests/test_observation_scoring.py` | 기존 점수/선택/렌더 경로와의 호환성 및 잘못된 입력 검사 |
| `tests/test_evaluate_observation_scores.py` | 마스크 혼입, 누락·변조, 저장 배열 인터페이스, 요인 대조 검사 |
| `tests/test_observation_score_study.py` | 장면 누출 방지, 집계, 개발 잠금, 실제 명령 구성 검사 |

재사용하는 함수는 `patch_statistics.summarize()`, `render_patches.checked_tables()`, `point_visibility()`, `select()`, 기존 `rasterize()`, `render_gaussians`와 그 기하 생성 함수다. 원본 패치 우선순위 렌더러의 `obs_for_culling`, `compose()`, `layer_ranks()`는 새 실행 경로에 넣지 않는다.

기존 `selection_granularity.py`는 거리만 사용하는 매니페스트와 특정 선택 관계를 전제로 하므로 새 실험에는 별도 평가기를 사용한다. 기존 평가기의 검사를 해제해 결과를 억지로 통과시키지 않는다.

## 4. 점수의 정확한 정의

모든 항은 **작을수록 좋은 비용**이다. 원본 촬영 카메라를 \(C_i\), 목표 카메라를 \(C_t\), 원본 패치 평균 위치를 \(X_i\), 정규화한 평균 법선을 \(n_i\), 평균 영상 내 신뢰도 백분위를 \(q_i\)라 한다.

### 4.1 거리 D

\[
D_i(C_t)=\frac{\|C_i-C_t\|_2}{b},\qquad
b=\operatorname{median}\{\|C_j-C_k\|_2:\|C_j-C_k\|_2>0\}.
\]

이는 카메라 중심끼리의 거리다. 표면과 카메라 사이 깊이가 아니다. 분모는 입력 카메라들에서만 계산하며 목표 RGB를 사용하지 않는다. 모든 카메라 중심이 같아 정규화할 수 없으면 중단한다.

### 4.2 신뢰도 비용 C

\[
C_i=1-q_i.
\]

기존 `patch_statistics.py`의 `mean_confidence_percentile`을 사용한다. 먼저 각 입력 영상 안에서 유한한 `confidence_raw`의 순위 백분위를 계산한 뒤 원본 패치에서 평균한다. 영상 간 원시 신뢰도 스케일 차이를 줄이기 위한 기존 방식이며, **백분위는 색 정확도의 보정된 확률이 아니다.** 원시 신뢰도와 백분위의 비교는 이번 기본 요인 격자에 포함하지 않는다.

### 4.3 법선 항 A: 기본 실험은 기존 함수의 목표 방향 정의

\[
A_i(C_t)=1-\operatorname{clip}\left(
n_i^{\mathsf T}\frac{C_t-X_i}{\|C_t-X_i\|_2},0,1\right).
\]

기본 설정은 `incidence="target"`이다. 이것은 **목표 시점에 대한 법선 정면성 비용**이며 기존 `patch_score()`의 항을 그대로 재사용한다. 원본 촬영 당시의 입사각과 같다고 설명하지 않는다.

코드는 `incidence="source"`도 지원한다. 이 경우 위 식의 \(C_t\)를 \(C_i\)로 바꾸어 실제 원본 촬영 방향의 입사각 비용을 계산한다. 이 정의를 사용하려면 **개발 시작 전에 별도 설정 파일·실험 ID·출력 디렉터리로 동결**해야 한다. 평가 결과를 보고 `target`에서 `source`로 바꿔 재시험한 결과를 같은 사전 계획의 결과처럼 합치지 않는다.

기존 `view_scores("angle")`의 원본–목표 광선 간 각도는 법선을 쓰지 않는 또 다른 값이다. 해당 각도 실험의 결과를 A의 결과로 재사용하지 않는다.

### 4.4 결측과 통계 단위

정확한 기존 함수 재사용을 위해 신뢰도 결측 비용은 0.5, 무효 법선 또는 길이 0 광선의 A 비용은 0이다. 무효 법선이 최상의 각도와 같은 비용을 받는 것은 약점이다. 이를 이번 실험에서 몰래 수정하지 않고, `missing_features`와 선택된 결측 관측 수에 기록한다. 결측 비용 0.5 등 다른 정책은 후속 점수 실험으로 별도 동결한다. 후보를 제거하면 점수 이외에 가시 후보까지 달라진다.

완전 요인 실험에서 **장면 전체에 신뢰도가 없거나 유효 법선이 하나도 없으면 실행을 중단**한다. 해당 요인을 측정할 수 없는 상황을 “효과 0”으로 보고하지 않는다. 일부 결측이 있는 경우에도 결측 수와 선택 비율을 함께 해석한다. 특징 값이 존재하더라도 경쟁 관측 사이에 차이가 작다면 순위가 바뀌지 않을 수 있다.

점수 단위는 `(view_id, local_patch_id)`로 식별하는 원본 패치다. `point_patch_id[observations.first]`로 관측 배열에 대응하고, 관측의 모든 점이 실제로 같은 원본 패치에 속하는지 검사한다. 같은 원본 패치가 여러 분할셀에 등장해도 같은 점수를 준다. 이를 분할셀별 통계로 바꾸면 B3의 부모 후보 집계 의미도 달라지므로 이번 실험의 범위 밖이다.

## 5. 8조건 완전 요인 설계

\[
S_i=w_DD_i+w_CC_i+w_AA_i.
\]

활성 항의 배율은 기존 복합 점수에서 가져온 `(1, 1, 0.25)`로 사전 고정한다. 연속 가중치 탐색은 수행하지 않는다. 개발 단계에서는 다음 점수 규칙 중 하나를 선택한다.

| ID | 거리 배율 | 신뢰도 배율 | 법선 배율 | 의미 |
|---|---:|---:|---:|---|
| N | 0 | 0 | 0 | 모든 점수가 같은 동률 규칙 대조군 |
| D | 1 | 0 | 0 | 기존 거리 기준 재현 |
| C | 0 | 1 | 0 | 신뢰도 단독 |
| A | 0 | 0 | 0.25 | 법선 방향 단독 |
| DC | 1 | 1 | 0 | 거리+신뢰도 |
| DA | 1 | 0 | 0.25 | 거리+법선 |
| CA | 0 | 1 | 0.25 | 신뢰도+법선 |
| DCA | 1 | 1 | 0.25 | 기존 복합 점수식 |

각 조건에서 **동일한 `scores` 배열을 B3와 B4에 각각 전달**한다. N은 무작위 선택이 아니다. 기존 frame/local-patch 순서의 결정적 동률 처리다. 따라서 효과는 이 고정 동률 정책 및 고정 가중치에 대한 효과이며 모든 가능한 점수 함수에 대한 일반 결론은 아니다.

법선 비용 단독 A에서 0.25는 순위를 바꾸지 않지만, 다른 항과 합칠 때에는 상대적인 크기를 정한다. 거리 비용은 1을 초과할 수 있고 C/A는 대체로 0~1 범위이므로, 배율을 같게 놓았다고 세 요인의 영향력이 같아지는 것도 아니다.

## 6. 고정하는 조건과 실행 중 검사

| 항목 | 고정 조건 |
|---|---|
| 입력 | 010판의 장소별 동일 5개 RGB-D, 동일 카메라·색·자세 정렬 |
| 분할 | 기존 `VP1_*replay*`의 points/observations/pieces와 `intersection="footprint"` |
| 가시성 | 기존 관측 단위 법선, 기존 AABB/투영 검사, normal checks 켬 |
| B3/B4 | 기존 부모 선택·분할셀 선택 및 B3 anchor fallback 유지 |
| 동률 | 원본 view/local patch 선택 동률, source frame/source pixel 깊이 동률 유지 |
| 시간 정책 | hysteresis 0, reverse false |
| 점 렌더링 | 기존 nearest footprint |
| 고정 3DGS | source-pixel footprint, scale 1.5, opacity 0.9, eps2d 0.3, 유효 alpha ≥0.5, 검정 배경 |
| 기하·외관 | 기존 Gaussian 생성 코드, 중심·RGB·크기·불투명도 최적화 없음 |

설정 파일은 원본 데이터 매니페스트·카메라 경로·기존 고정 구현·역사적 CSV의 SHA-256을 포함한다. 각 실행은 모든 입력 파일, 실제 점수·가시 후보·선택 배열, 점 버퍼 및 사용한 코드의 해시를 남긴다. 평가기는 같은 점수/후보였는지 확인하고 `select()`를 다시 호출해 저장 선택을 검증한다. Gaussian의 선택 배열은 대응 점 렌더링 선택과 정확히 같아야 한다.

모든 Gaussian 조건의 Torch/gsplat/CUDA 버전과 backend/source-label 규약도 같아야 한다. 개발 잠금에는 Python·NumPy·SciPy·Pillow·Torch·gsplat·CUDA 버전과 GPU 정보를 포함하며, 평가 실행 전에 현재 환경과 일치하는지 확인한다. 기존 기록의 버전과 완전히 동일한 환경인지는 별도로 확인하되, 기존 D 수치의 재현 검사를 통과하기 전에는 새 비교를 확정하지 않는다. 환경 기록은 [기존 GPU manifest](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP5_office-diverse-B4-replay-20261127-001/manifest.json)와 [기존 재현 문서](view_dependent_rgbd_point_patch_reproduce.md)를 참조한다.

## 7. 개발 장면과 평가 장면

한 장소의 입력·평가 사진 전체를 같은 분할에 둔다. 물리적 장면 중복, 사진 중복, 입력과 평가 사진의 중복을 코드에서 거부한다.

| 용도 | 장면 | 입력 사진 | 실제 목표 사진 |
|---|---|---|---|
| 개발 | corridor / delivery area | 0697, 0698, 0699, 0701, 0702 | 0700 |
| 개발 | pipes | 0635, 0636, 0638, 0642, 0643 | 0634, 0644, 0645 |
| 개발 | meadow | 6536, 6538, 6539, 6540, 6547 | 6537, 6541, 6560 |
| 평가 | office | 0219, 0229, 0242, 0251, 0252 | 0220, 0250, 0255 |
| 평가 | terrace | 0259, 0276, 0278, 0279, 0284 | 0277, 0283, 0285 |

개발은 3장소·7사진, 평가는 2장소·6사진이다. 예를 들어 office 0250을 개발에 두고 office 0255를 평가에 두는 분할은 허용하지 않는다. 전체 실제 ID와 순서는 설정 파일에 있다.

**이 평가는 이미 결과가 알려진 장소의 후향 평가다.** office/terrace의 실패 사례가 가설의 동기이므로 완전히 보지 않은 독립 시험이라고 부를 수 없다. 010판의 전체 5장소 평균 1.19%와 새 2장소 평가 평균을 같은 모집단의 전후 결과처럼 비교하지 않는다. 강한 일반화 주장을 하려면 새 장소를 먼저 정하고 동일한 설정을 동결한 다음 별도 검증해야 한다. 새 장소의 성능은 현재 제공하지 않는다.

## 8. 지표: 세 질문을 분리한다

### 8.1 공통 평가 영역

각 사진·각 backend에서 8조건 × B3/B4의 모든 유효 마스크를 교집합으로 취한다. 주 색 오차는 이 **전 조건 공통 마스크**의 8비트 채널 평균 MAE다. 한 점수에서 어려운 픽셀을 그리지 않아 MAE만 낮아지는 효과가 조건 간 비교에 개입하지 않게 한다.

이 마스크도 결과에 의해 결정되며 공통 지지 영역 밖의 정확성을 보장하지 않는다. 따라서 다음을 함께 저장한다.

- 전 조건 공통 마스크의 면적·픽셀 수 및 MAE.
- 각 결과의 전체 피복률과 거리 기준 대비 피복률 차이(%p).
- 미표시 픽셀에 채널당 255의 오차를 부과한 전체 화면 MAE.
- 기존 논문과 같은 조건별 B3∩B4 마스크의 MAE: 기존 결과 재현용 보조 지표.
- 기준 영상 휘도 경계 띠의 공통 MAE, 출처가 달라진 영역의 오차, 변경 분할셀·부모·fallback 수.

공통 영역이 없으면 해당 MAE는 `null`, 기준 MAE가 0이면 상대 개선율은 `null`이다. 결측을 0 개선이나 실패 프레임 제외 평균으로 바꾸지 않는다. 장소 균등 집계와 요인 요약은 요구한 사진이 하나라도 결측이면 그 지표를 `null`로 남긴다. 평가기 개별 지표 요약은 유효 사진 수도 함께 기록한다.

### 8.2 점수 효과

같은 방법 \(m\in\{B3,B4\}\) 안에서 거리 기준 D와 새 점수 \(s\)를 비교한다.

\[
R_{m,s}=100\frac{E_{m,D}-E_{m,s}}{E_{m,D}}.
\]

`B3_D→B3_s`와 `B4_D→B4_s`를 각각 저장한다. 점수를 바꿔 B3가 나빠졌기 때문에 B4/B3 비율만 좋아진 경우를 실제 B4 개선으로 해석하지 않는다.

### 8.3 선택 단위 효과

\[
G_s=100\frac{E_{B3,s}-E_{B4,s}}{E_{B3,s}}.
\]

같은 점수에서 B3와 B4를 비교한다. 이 비교에서도 주 지표는 전 조건 공통 마스크다. `pairwise_granularity_gain_pct`는 010판 방식의 조건별 공통 마스크 결과이며 점수 규칙을 선택할 주 지표로 쓰지 않는다.

### 8.4 요인의 개별 효과와 결합 효과

8조건의 동일 마스크 MAE에서 유한차분을 계산한다. D 주효과는 C/A의 네 조합에 대해 `E(D 켬)−E(D 끔)`을 평균한다. DC 상호작용은 A의 두 상태에서 `E_DC−E_D−E_C+E_N`을 평균한다. DA, CA와 3요인 상호작용도 같은 방식으로 구한다. **여기서는 음의 MAE 차이가 유리**하므로 양수가 유리한 상대 개선율과 부호 규약을 구별한다.

`factorial.csv`에 사진별 차이를 저장하고, `scene_balanced_factorial.json`에서 장소 안 평균→장소 균등 평균으로 집계한다. `B4_minus_B3_effect`는 같은 요인 효과가 선택 단위에 따라 얼마나 다른지 나타낸다. 관련 사진·픽셀을 독립 표본으로 간주한 유의성 검정이나 신뢰구간은 만들지 않는다. 평가 장소가 둘뿐인 결과는 기술적 비교로 해석한다.

## 9. 개발 단계의 정책 결정 및 잠금

1. 개발 3장소의 모든 8조건을 실행하고 평가한다. 평가 장소 RGB는 점수 계산·정책 선택에 사용하지 않는다.
2. D 조건을 010판의 해당 장소별 원자료와 비교한다. 과거 쌍별 MAE 허용차는 0.01, 피복률 비율 허용차는 0.0001(0.01%p)이다. CPU의 D 선택/영상 정확 일치 검사와 GPU 수치 재현 허용차는 별개다.
3. N은 요인 대조용으로만 남긴다. 나머지 7조건 중 각 개발 사진·각 방법의 피복률 손실이 D 대비 2%p 이내이고 전 조건 공통 면적이 50% 이상인 조건만 후보로 둔다. 결측 개선율이 있으면 해당 조건은 선택하지 않는다.
4. 사진별 `R_m,s`를 장소 안에서 평균하고, 장소를 같은 비중으로 평균한 뒤 B3/B4 두 값을 동일 비중으로 평균하여 목적함수를 만든다. B4/B3 비율만 높이는 정책은 선택 기준이 아니다. B3/B4 각각의 효과는 별도로 보고하므로 한 방법의 손실이 다른 방법의 이득에 가려졌는지도 판단할 수 있다.
5. 목적함수는 동률 판정 때만 소수점 12자리로 반올림한다. 동률이면 활성 요인이 적은 조건, 그다음 설정 파일의 순서를 사용한다. D는 항상 후보이므로 새 점수의 평균 이득이 없을 때 D가 남을 수 있다. 모든 후보가 기준을 못 맞추면 실험을 실패/불충분으로 남기고 평가 결과를 열어 기준을 고치지 않는다.
6. `freeze`는 개발 실행·코드·설정·입력·프레임·출력 해시를 다시 확인하고 선택 정책을 잠근다. `run --split evaluation`은 이 잠금이 없거나 변경되었으면 중단한다.

평가 장소에서도 사전 지정된 모든 요인 조건을 보고하되, 개발에서 선택한 정책의 최종 효과와 전체 요인 대조를 구별한다. 평가 결과에서 다시 가장 좋은 정책을 골라 개발 선택처럼 보고하지 않는다. 코드를 수정하거나 가중치·결측 정책·각도 정의를 바꿨다면 새 개발 실행과 새 잠금이 필요하다.

**구현 순서상 D의 역사적 수치 비교는 각 분할의 모든 렌더링·평가가 끝난 뒤, 잠금 및 성공 집계 전에 수행된다.** 시작 전에는 입력 해시·환경·분할을 검사한다. 이를 렌더링 전의 수치 재현 통과로 표현하지 않는다.

## 10. 실행 방법

저장소 루트에서 실행한다. `python`은 기존 RGB-D/gsplat 환경의 인터프리터를 가리켜야 한다. 무관한 최신 패키지를 설치하여 기존 실험 환경을 바꾸는 작업은 이 코드에 포함하지 않았다.

### 10.1 코드 검증과 실행 전 검사

```bash
python -m unittest discover -s tests -v

python -m experiments.VP3_evaluation.run_observation_score_study \
  --config experiments/VP3_evaluation/configs/observation_score_ablation.json \
  preflight --split all --out results/observation_score_preflight.json
```

`preflight`가 `blocked`이면 종료 코드 2를 반환하며 누락 파일과 환경을 나열한다. 실제 데이터·CUDA가 없어도 테스트의 임시 배열 검사는 실행할 수 있다. 테스트 통과를 실측 화질 개선으로 간주하지 않는다.

명령 구성만 검토하려면 다음을 사용한다. 계획 JSON에는 `planned_only`와 `performance_experiment_executed=false`가 저장된다.

```bash
python -m experiments.VP3_evaluation.run_observation_score_study \
  --config experiments/VP3_evaluation/configs/observation_score_ablation.json \
  plan --split development \
  --run-root results/observation_score_dev_001 \
  --out results/observation_score_commands_001.json
```

### 10.2 개발 실행

```bash
python -m experiments.VP3_evaluation.run_observation_score_study \
  --config experiments/VP3_evaluation/configs/observation_score_ablation.json \
  run --split development --out results/observation_score_dev_001
```

원본 패치 통계 폴더를 지정하지 않은 경우, 동일한 동결 VP1의 원본 입력에서 통계를 한 번 계산한다. 통계 계산은 분할이나 점 배열을 재생성하지 않는다. 이후 8조건의 점 선택과 B3/B4의 고정 Gaussian을 실행한다. 셸 문자열 조합 대신 인수 배열로 subprocess를 호출하며, 단계별 로그를 남긴다.

### 10.3 개발 결과에서 정책 잠금

```bash
python -m experiments.VP3_evaluation.run_observation_score_study \
  --config experiments/VP3_evaluation/configs/observation_score_ablation.json \
  freeze --development-run results/observation_score_dev_001 \
  --out results/observation_score_lock_001.json
```

실제 개발 측정이 끝나지 않은 계획·CPU point-only 결과·불완전한 결과로는 잠금을 만들 수 없다.

### 10.4 평가 실행

```bash
python -m experiments.VP3_evaluation.run_observation_score_study \
  --config experiments/VP3_evaluation/configs/observation_score_ablation.json \
  run --split evaluation --out results/observation_score_eval_001 \
  --lock results/observation_score_lock_001.json
```

출력 디렉터리는 새 경로여야 한다. 기존 결과를 덮어쓰거나 일부 실패 조건을 생략하여 성공으로 집계하지 않는다. 실패한 실행의 매니페스트·로그를 보존하고 수정 후 새 실행 ID를 사용한다.

단일 점수의 선택만 직접 확인하려면 다음 모듈을 사용할 수 있다. 이 하위 명령은 개발/평가 잠금을 관리하지 않으므로 최종 연구 보고에는 위 study runner를 사용한다.

```bash
python -m experiments.VP2_render.observation_scoring \
  --patches results/VP1_office-diverse-replay-20261127-001 \
  --statistics /absolute/path/to/office_statistics \
  --path results/VP0_office-diverse-aligned-20261127-001/camera_path.json \
  --weights 1 1 0.25 --incidence target \
  --out results/observation_score_manual_check
```

## 11. 입력 데이터와 경로 복구

GitHub 체크아웃에는 연구 코드·기록된 매니페스트·CSV가 있지만 이번 환경에서 `points.npz`, `observations.npz`, `pieces.npz`, 원본 예측 NPZ 및 실제 기준 PNG는 없다. 가짜 파일을 생성해 그 경로를 채우지 않는다. 기존 실험 호스트에서 해당 파일을 복구한 후 기록된 해시와 일치하는지 확인해야 한다.

매니페스트 내부 경로는 기존 호스트의 `/home/hlee221212/works/gradresearch/rgbd_patch_rendering/...`를 가리킨다. 원래 호스트에서 실행하거나 동일 파일에 대한 명시적 경로 연결을 준비해야 한다. JSON 경로를 임의로 고쳐 기존 해시를 무시하는 기능은 제공하지 않는다. 경로를 변경하는 새 데이터 패키지가 필요하면 그 변환 자체를 별도 기록하고 내용 동일성을 검증한 후 새로운 설정을 개발 전에 동결한다.

이번 사전 검사에서는 누락 파일 58개와 `torch`, `gsplat` 모듈 부재를 확인했고, 현재 확인 가능한 28개 파일에서는 해시 불일치를 찾지 않았다. 이 수는 현재 체크아웃의 상태이며 일반적인 설치 필요 파일 수가 아니다. 자세한 실제 검증 범위는 [검증 기록](observation_scoring_validation.md)을 참조한다.

## 12. 실행 완료 후 확인할 산출물과 판정

| 출력 | 확인할 내용 |
|---|---|
| 실행 루트 `manifest.json` | development/evaluation, 코드·설정 해시, 완료/실패, 개발 선택 정책 |
| `baseline_reproduction.json` | D가 같은 사진·같은 마스크의 기존 수치를 허용차 안에서 재현했는지 |
| `scene_balanced_summary.json` | 조건·backend·방법별 장소 평균 및 장소 균등 평균 |
| `scene_balanced_factorial.json` | D/C/A 주효과, DC/DA/CA/DCA 상호작용, B4−B3 효과 차이 |
| 장소별 `feature_support.json` | 실제 신뢰도·법선 항이 존재하는지 |
| 장소별 `evaluation/metrics.csv` | 사진별 모든 지표와 개선율; 악화 사례 포함 |
| `selection.csv` | 출처·분할셀·부모 변화, fallback, 새로 선택/소실된 분할셀 |
| `factorial.csv` | 사진별 주효과·상호작용 및 결측 |
| 각 point/gaussian 폴더 | PNG, 선택/유효성/깊이 버퍼, 입력 및 실행 근거 |

최종 결과 표에는 먼저 D와 개발에서 잠근 정책을 같은 평가 사진에서 비교하고, B3와 B4 각각의 개선율·피복률·전체 화면 오차를 쓴다. 이어 8조건 전체 및 요인 대조를 제시한다. office 0250·0255, terrace 0283을 다른 사진보다 더 높은 비중으로 평균하지 않으며, 이 세 사례만 좋아졌다는 이유로 전체 성공을 선언하지 않는다.

양호한 결과는 새 점수의 장면별·방법별 오차 감소와 유지되는 피복률로 설명한다. 개선이 없거나 악화되면 그대로 기록한다. 그 경우에도 “어떤 관측을 부분 대체할 수 있는가”라는 분할셀의 역할과 “어떤 관측이 더 정확한가”라는 순위 문제를 분리한 실험 결과가 남는다. 현재는 새 실측 결과가 없으므로 이 계획서에 성공률·기대 개선율·새 성능 표를 넣지 않았다.
