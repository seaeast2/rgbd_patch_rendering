# 관측 점수 실험을 위한 기존 연구·구현 중복 감사

작성일: 2026-12-04 (한국 시간)  
검토 기준 커밋: `1fec36f4c41ad7087d72fe316c2ec15a06eb3170`  
대상 논문: `docs/VP3_thesis-draft-20261127-010/thesis_draft.md`  
상태: 기존 코드·기록의 읽기 전용 감사. 이 문서의 수치는 기존 CSV/JSON에서 확인한 값이며, 새로운 관측 점수의 실측 성능을 나타내지 않는다.

## 1. 감사 결론

거리, 시선 방향, 신뢰도, 법선을 사용한 구현과 일부 실행 기록은 이미 있다. 따라서 새 실험을 이러한 항목의 최초 도입으로 설명해서는 안 된다. 이번 실험이 구별되는 지점은 **동결한 분할셀·가시성 검사·렌더러에서 B3와 B4에 동일한 점수 배열을 적용하고, 거리·신뢰도·법선 각도 비용의 개별 및 결합 효과를 장소 분리 조건에서 검증하는 것**이다.

기존 `render_patches.py`의 `select()`는 B3와 B4 모두 외부 `scores`를 받을 수 있다. 그러나 기존 CLI는 B4에만 새 점수를 넘긴다. 또한 `render_patch_priority.py`는 관측 점수와 함께 가시성 검사와 화면 합성 규칙을 바꾼다. 이 스크립트 전체를 그대로 실행한 결과는 관측 점수만의 효과로 해석할 수 없다. 재사용 범위는 점수 함수·원본 패치 통계·기존 선택 함수로 한정해야 한다. [S2, S3, S4]

## 2. 010판의 기준 수치와 원자료

논문 010판의 표 A-2와 연결되는 원자료는 다음 두 파일이다. 이름이 비슷한 초기 `VP3_eth3d-diverse-holdouts-20261127-001` 결과와 혼용하지 않는다. [S1, S5, S6]

- `results/VP3_eth3d-13-replay-20261127-001/per_target.csv`
- `results/VP3_eth3d-13-replay-20261127-001/summary.json`

아래는 원자료의 `backend=gaussian` 행이다. RGB MAE는 채널당 0~255 단위이며 B3·B4가 모두 유효한 픽셀에서 계산되었다. 수치는 재렌더링 결과가 아니라 저장된 CSV의 재확인이다.

| 장면·평가 사진 | 공통 MAE B3 | 공통 MAE B4 | B3 대비 B4 감소율 (%) | 공통 화면 비율 |
|---|---:|---:|---:|---:|
| `office_DSC_0250` | 19.826313389215404 | 15.444595176156984 | +22.100519279806562 | 0.9995800973865878 |
| `office_DSC_0255` | 23.286472860452335 | 26.83182700753548 | −15.224951276774329 | 0.9999537721893491 |
| `terrace_DSC_0283` | 12.817573181992728 | 14.954099514410364 | −16.668727395441906 | 0.999857464250493 |

감소율은 `100 × (MAE_B3 − MAE_B4) / MAE_B3`이다. 양수는 B4에 유리하고 음수는 B4에 불리하다. 논문에 인용된 `22.10%`, `−15.22%`, `−16.67%`는 이 값들을 반올림한 결과다. [S5]

고정 3DGS의 장소 균등 평균 감소율은 `1.1916969200332004%`다. 각 평가 사진의 상대 감소율을 먼저 계산하고, 같은 장소 안에서 평균한 뒤, 다섯 장소를 같은 비중으로 평균한다. 전체 13장을 단순 평균하거나 MAE 합계의 비율을 구하는 방식과 다르다. 기존 기록에서는 13장 중 10장의 공통 MAE가 감소했고, 감소율 5% 이상 및 피복률 손실 2%p 이내를 함께 만족한 사진은 4장이었다. 이 값 역시 기존 결과다. [S6, S7]

## 3. 기존 실험과의 중복 표

| 기존 구현·실행 | 이미 확인한 내용 | 이번 점수 실험과의 중복·차이 | 근거 |
|---|---|---|---|
| `render_patches.py`, `VP2_corridor-distance-20261127-001` | 촬영 카메라와 목표 카메라의 거리 순위 | D 조건은 재현 대조군이다. 새로운 점수의 성능 이득으로 세지 않는다. | [S2, S8] |
| `VP2_corridor-angle-20261127-001`, `VP2_corridor-angle-replay-20261127-001` | 원본 시선과 목표 시선의 방향 차이를 B4 선택에 적용 | B3는 거리만 유지했다. 법선 입사각이 아니라 광선 간 각도다. 동일 점수를 양쪽에 적용한 D/C/A 요인 실험과 다르다. | [S2, S9] |
| `VP2_corridor-combined-20261127-001`, `VP2_corridor-combined-replay-20261127-001` | B4에 정규화 거리와 광선 간 방향 비용의 합을 적용 | 신뢰도 항이 없으며, B3는 거리만 사용했다. | [S2, S10] |
| `VP2_corridor-patch-priority-20261127-001`, `...-002`, `VP2_priority-replay-20261127-001` | 원본 패치의 D + 신뢰도 비용 + 0.25 × 법선 비용 | B4만 실행했다. 관측 법선 대신 원본 패치 평균 법선으로 가시성을 검사하고 깊이 대역 기반 패치 합성까지 적용했다. 점수만의 독립 효과가 아니다. | [S3, S11, S12] |
| `endpoint_confidence.py`, `VP3_endpoint-confidence-replay-20261127-001` 및 초기 `VP3_corridor-confidence-*` | 두 입력 카메라의 끝점에서 원시 신뢰도와 영상 내 백분위를 비교 | 저장된 B4 선택 이후의 진단이다. 입력 원본 `delivery_DSC_0702`의 끝점이며, 독립 평가 사진에서 점수 조합을 비교한 실험이 아니다. | [S13, S14] |
| `patch_statistics.py` | 원본 `(view_id, local_patch_id)`마다 평균 신뢰도·평균 백분위·평균 깊이·평균 법선 집계 | 새 특징을 추정하는 모델을 만들 필요 없이 재사용할 수 있다. 신뢰도가 색 오차를 예측한다는 검증 결과는 아니다. | [S4] |
| `floor_color_ablation.py`, `VP3_corridor-floor-near-color-replay-20261127-001` | RGB 분할 비용을 제거하고 바닥 조각 수·경계 원인을 비교 | 관측 점수 대신 분할을 바꾸는 실험이다. 이번에는 동결 조건 밖이다. | [S15, S16] |
| `VP3_corridor-floor-near-replay-20261127-001`, `...wide-replay...`, `VP3_footprint-rerun-20261127-001` | 점 대응과 면적 투영을 비교하고 분할셀을 다시 생성 | 분할 구성 및 표본 지지 영역의 효과다. 이번 점수 조합마다 분할을 다시 생성하면 통제가 깨진다. | [S1, S17] |
| `VP2_corridor-no-normals-replay-20261127-001`, `VP4_normal-turn-replay-20261127-001` | 법선 후면 제거 조건을 켜거나 끄고 지원 영역을 검사 | 가시 후보의 생존 여부를 바꾼다. 선택 점수의 법선 항만 켜고 끄는 것과 다르다. | [S18, S19] |
| `VP3_eth3d-13-replay-20261127-001` 및 장소별 `VP3_*paired-replay*` | 같은 거리 순위·같은 후보를 받은 부모 선택 B3와 분할셀 선택 B4의 비교 | 이번 실험의 기준 재현 대상이다. D/C/A의 개별·결합 효과나 장소를 분리한 점수 선택은 검증하지 않았다. | [S5, S6, S7] |

`angle`과 `combined` replay 기록은 각각 B4의 전체 경로 관측 전환 수 556회, B3 149회를 담고 있다. 초기 점 대응 결과에는 1,622회와 329회가 기록되어 있다. 두 버전을 섞어 관측 점수의 이득으로 설명하면 안 된다. 전환 수가 같은 사실도 색 정확도나 깜빡임이 같다는 증거는 아니다. [S8, S9, S10]

## 4. 이름이 비슷한 세 각도는 서로 다르다

표면 중심을 `X`, 원본 촬영 카메라를 `C_i`, 목표 카메라를 `C_t`, 원본 카메라를 향하게 정렬한 단위 법선을 `n`이라 한다.

| 항목 | 정의 | 기존 구현 또는 실험 범위 |
|---|---|---|
| 목표 시점 법선 정면성 비용 | `1 − clip(dot(n, normalize(C_t − X)), 0, 1)` | `render_patch_priority.patch_score()`의 법선 항. 기존 조합 재사용의 기준이다. |
| 원본 촬영 입사각 비용 | `1 − clip(dot(n, normalize(C_i − X)), 0, 1)` | 원본 관측이 표면을 얼마나 비스듬히 촬영했는지를 나타낸다. 기존 `patch_score()`가 계산하는 값은 아니다. |
| 원본–목표 광선 방향 차이 | `1 − clip(dot(normalize(C_i − X), normalize(C_t − X)), −1, 1)` | `render_patches.view_scores("angle")`. 법선이 필요하지 않다. 기존 구현은 앵커 분할셀 중심을 사용한다. |

계획서와 실행 매니페스트는 A가 어느 정의인지 명시해야 한다. 기존 점수 함수를 재사용하면서 그 항을 원본 촬영 입사각으로 설명하면 구현과 해석이 어긋난다. 원본 촬영 입사각 또는 광선 간 방향 차이를 추가 비교하려면 별도 요인이나 후속 실험으로 사전 등록하고, 이번 법선 항과 혼합해 보고하지 않는다. [S2, S3]

### 기존 결측 법선 처리의 한계

기존 `patch_score()`는 `normal_valid=False`이거나 목표 방향 길이가 0이면 `cosine=1`을 사용한다. 결과적으로 A 비용은 0이 된다. 유효하지 않은 법선을 최고의 정면 관측과 같은 비용으로 취급하므로, **법선이 불확실한 후보가 오히려 유리해질 가능성**이 있다. 이는 코드에서 확인한 처리 규칙이며, 이 때문에 실제 장면이 악화되었다는 실험 결과는 아직 없다. [S3]

기존 함수의 정확 재사용 조건은 이 규칙을 그대로 기록해야 한다. 결측 비용을 0.5 또는 다른 값으로 바꾸거나 결측 후보를 제거하는 변경은 별도 사전 등록 실험이 필요하다. 특히 후보 제거는 가시 후보 고정 조건을 바꾸므로 단순 점수 가중치 실험과 함께 바꾸지 않는다. 신뢰도 결측은 기존 함수에서 `C=0.5`로 처리한다.

## 5. 재사용할 부분과 고정할 부분

`render_patches.select()`는 내부에서 B3/B4의 구분 이전에 외부 `scores`를 읽는다. 따라서 두 호출에 같은 배열을 전달할 수 있다. 반면 기존 CLI는 `scores if method == "B4" else None`을 사용한다. 이 호출부 차이를 해결해야 동일 점수 체계가 된다. [S2]

원본 패치 통계는 `patch_statistics.summarize()`를 재사용하며 `point_patch_id[obs["first"]]`로 관측 테이블에 대응시킬 수 있다. 동일한 원본 `(view_id, local_patch_id)`에 속하는 여러 분할셀 관측은 동일한 점수를 받는다. 분할셀별 통계로 바꾸면 B3가 부모 후보들 중 어떤 자식 점수를 기준으로 원본 패치를 고르는지도 변하므로, 이번 원본 패치 점수 실험과 별도로 다뤄야 한다. [S2, S4]

점수 조합을 바꿀 때 고정해야 할 것은 입력 RGB-D/카메라, 원본 패치·분할셀·관측 테이블, 가시성 검사, 타이 규칙, B3 앵커 대체 규칙, 점 rasterizer, Gaussian 생성·합성 설정이다. `render_patch_priority.py`의 `obs_for_culling`, `compose()`, `layer_ranks()`는 이번 runner에 옮기지 않는다. [S2, S3]

010판 실측 집계 코드가 검증하는 Gaussian 설정은 다음과 같다. [S7]

| 설정 | 동결값 |
|---|---|
| `tangent_footprint` | `source-pixel` |
| `tangent_scale_multiplier` | `1.5` |
| `coverage_alpha_threshold` | `0.5` |
| `opacity` | `0.9` |
| `eps2d` | `0.3` |

중심·색·공분산을 관측 점수별로 재학습하면 점수만의 효과를 해석할 수 없다. 같은 관측 선택 배열을 기존 고정 3DGS에 전달해야 한다.

## 6. 개발·평가 장소 분리와 식별자

아래는 010판 표 4-2 및 기존 VP0 매니페스트의 실제 식별자다. 새 실험의 기본 분리는 개발 3장소·7사진, 평가 2장소·6사진이다. [S1, S20–S24]

| 역할 | 장소 키 | 입력 원본 ID 접두어와 번호 | 평가 대상 ID |
|---|---|---|---|
| 개발 | `corridor` | `delivery_DSC_`: 0697, 0698, 0699, 0701, 0702 | `delivery_DSC_0700` |
| 개발 | `pipes` | `pipes_DSC_`: 0635, 0636, 0638, 0642, 0643 | `pipes_DSC_0634`, `pipes_DSC_0644`, `pipes_DSC_0645` |
| 개발 | `meadow` | `meadow_DSC_`: 6536, 6538, 6539, 6540, 6547 | `meadow_DSC_6537`, `meadow_DSC_6541`, `meadow_DSC_6560` |
| 후향 평가 | `office` | `office_DSC_`: 0219, 0229, 0242, 0251, 0252 | `office_DSC_0220`, `office_DSC_0250`, `office_DSC_0255` |
| 후향 평가 | `terrace` | `terrace_DSC_`: 0259, 0276, 0278, 0279, 0284 | `terrace_DSC_0277`, `terrace_DSC_0283`, `terrace_DSC_0285` |

동일 사무실의 0250과 0255는 입력과 표면을 공유한다. 하나를 개발에 두고 다른 하나를 평가에 두는 분리는 장소 일반화를 검증하지 못하므로 사용하지 않는다.

다섯 장소 모두 이전 논문에서 결과가 공개되었고, office/terrace의 실패가 이번 가설을 촉발했다. 따라서 office/terrace를 새 점수의 가중치 결정에 사용하지 않더라도 **이미 알려진 장면에 대한 후향 평가**라고 명시한다. 완전히 보지 않은 독립 시험 또는 블라인드 시험으로 표현하지 않는다. 강한 일반화 주장이 필요하면 새 장소를 결과 확인 전에 동결해 후속 평가해야 한다.

### 010판 replay와 대응되는 실행 경로

아래 경로는 모두 저장소 루트 기준이다. 각 행에서 동일 장소의 VP0 경로, VP1 테이블, VP2 선택과 VP5 렌더링을 짝지어야 한다. 날짜와 실행번호를 유지해 초기 실행과 혼용하지 않는다. [S20–S29]

| 장소 | 정렬·평가 VP0 | 분할셀 VP1 | 기본 선택 VP2 |
|---|---|---|---|
| corridor | `results/VP0_corridor-holdout-aligned-20261127-001/manifest.json` | `results/VP1_corridor-holdout-replay-20261127-001/` | `results/VP2_corridor-holdout-replay-20261127-001/` |
| pipes | `results/VP0_pipes-diverse-aligned-20261127-001/manifest.json` | `results/VP1_pipes-diverse-replay-20261127-001/` | `results/VP2_pipes-diverse-replay-20261127-001/` |
| meadow | `results/VP0_meadow-diverse-aligned-20261127-001/manifest.json` | `results/VP1_meadow-diverse-replay-20261127-001/` | `results/VP2_meadow-diverse-replay-20261127-001/` |
| office | `results/VP0_office-diverse-aligned-20261127-001/manifest.json` | `results/VP1_office-diverse-replay-20261127-001/` | `results/VP2_office-diverse-replay-20261127-001/` |
| terrace | `results/VP0_terrace-diverse-aligned-20261127-001/manifest.json` | `results/VP1_terrace-diverse-replay-20261127-001/` | `results/VP2_terrace-diverse-replay-20261127-001/` |

Gaussian 결과는 corridor의 경우 `results/VP5_corridor-holdout-B3-replay-20261127-001/`와 `...-B4-replay-.../`, 나머지는 `results/VP5_<scene>-diverse-B3-replay-20261127-001/`와 `...-B4-replay-.../`이다. 쌍별 평가 결과는 `results/VP3_corridor-holdout-paired-replay-20261127-001/` 및 `results/VP3_<scene>-diverse-paired-replay-20261127-001/`이다. [S5, S6]

기존 매니페스트에는 실행 호스트의 절대 경로가 포함된다. 파일 위치를 다른 호스트로 옮긴 경우 경로를 명시적으로 대응시키되, 경로가 안 맞는다고 다른 데이터로 조용히 대체하거나 무결성 검사를 생략하지 않는다.

## 7. 평가 해석에서 추가로 피해야 할 혼동

같은 새 점수 아래의 `B3 → B4` 개선율만 보고 점수가 좋아졌다고 결론 내릴 수 없다. 새 점수가 B3를 더 악화시켜도 상대 개선율이 커질 수 있다. 따라서 다음 세 비교를 나눠 보고해야 한다.

1. 같은 선택 단위에서 거리 기준 대비 점수 효과: `B3_D → B3_s`, `B4_D → B4_s`.
2. 동일한 점수에서 선택 단위 효과: `B3_s → B4_s`.
3. 새 점수가 두 선택 단위에 다르게 기여하는 정도: 위 두 점수 효과의 차이.

010판은 각 B3/B4 쌍의 공통 유효 마스크에서 MAE를 계산한다. 점수 조합이 달라지면 이 마스크도 달라질 수 있다. 점수 간 비교에서는 모든 조건에 같은 픽셀 마스크를 사용하거나 사전에 정한 ROI에서 빈칸 페널티를 함께 적용해야 한다. 기존 쌍별 공통 MAE는 010판 재현·호환 수치로 별도 보존한다. 공통 영역 크기, 전체 화면 비용, 피복률 손실을 함께 보고하지 않으면 어려운 픽셀을 포기한 조건이 좋아 보일 수 있다. [S1, S7]

프레임이나 픽셀은 같은 입력과 표면을 반복 관측하므로 독립 표본으로 취급하지 않는다. 이번 후향 평가 장소는 두 곳뿐이다. 장소별 손익, 사진별 부호, 최악 악화와 사전 지정 실용 문턱을 보고하고, 적은 장소 수를 많은 픽셀 수로 보완한 통계적 일반화를 주장하지 않는다.

## 8. 감사 범위와 미실행 사항

이 문서는 지정 커밋의 코드·논문·실행 매니페스트·CSV를 대조한 결과다. 기존 기록의 존재 및 구현 차이를 확인했지만, 원본 RGB-D 캐시로 새 점수 조건을 렌더링하지 않았다. 신뢰도 또는 법선 비용이 실제로 색 오차를 줄인다는 결론, 새로운 개선율, 실행 시간, 유의확률은 작성하지 않았다. 향후 새 결과는 고유 실행 디렉터리와 실제 로그·원시 지표에 근거해 추가해야 한다.

## 고정 커밋 출처

모든 링크는 검토 당시 커밋으로 고정했다. 아래 `S` 번호는 이 문서 안에서 사용한 근거 식별자다.

- [S1 — 논문 010판](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/docs/VP3_thesis-draft-20261127-010/thesis_draft.md)
- [S2 — render_patches.py](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/experiments/VP2_render/render_patches.py)
- [S3 — render_patch_priority.py](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/experiments/VP2_render/render_patch_priority.py)
- [S4 — patch_statistics.py](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/experiments/VP1_patches/patch_statistics.py)
- [S5 — 13사진 원시 지표 CSV](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP3_eth3d-13-replay-20261127-001/per_target.csv)
- [S6 — 13사진 집계 JSON](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP3_eth3d-13-replay-20261127-001/summary.json)
- [S7 — diverse_holdouts.py](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/experiments/VP3_evaluation/diverse_holdouts.py)
- [S8 — 초기 거리 선택 요약](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP2_corridor-distance-20261127-001/summary.json)
- [S9 — angle replay](https://github.com/seaeast2/rgbd_patch_rendering/tree/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP2_corridor-angle-replay-20261127-001)
- [S10 — combined replay](https://github.com/seaeast2/rgbd_patch_rendering/tree/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP2_corridor-combined-replay-20261127-001)
- [S11 — priority 초기 기록](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP2_corridor-patch-priority-20261127-002/manifest.json)
- [S12 — priority replay](https://github.com/seaeast2/rgbd_patch_rendering/tree/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP2_priority-replay-20261127-001)
- [S13 — endpoint_confidence.py](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/experiments/VP3_evaluation/endpoint_confidence.py)
- [S14 — 끝점 신뢰도 진단](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP3_endpoint-confidence-replay-20261127-001/manifest.json)
- [S15 — floor_color_ablation.py](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/experiments/VP3_evaluation/floor_color_ablation.py)
- [S16 — 바닥 RGB 비용 제거 기록](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP3_corridor-floor-near-color-replay-20261127-001/manifest.json)
- [S17 — 면적 투영 재실행 기록](https://github.com/seaeast2/rgbd_patch_rendering/tree/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP3_footprint-rerun-20261127-001)
- [S18 — 법선 검사 해제 기록](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP2_corridor-no-normals-replay-20261127-001/manifest.json)
- [S19 — 법선·회전 경로 기록](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP4_normal-turn-replay-20261127-001/manifest.json)
- [S20 — corridor VP0](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP0_corridor-holdout-aligned-20261127-001/manifest.json)
- [S21 — pipes VP0](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP0_pipes-diverse-aligned-20261127-001/manifest.json)
- [S22 — meadow VP0](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP0_meadow-diverse-aligned-20261127-001/manifest.json)
- [S23 — office VP0](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP0_office-diverse-aligned-20261127-001/manifest.json)
- [S24 — terrace VP0](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP0_terrace-diverse-aligned-20261127-001/manifest.json)
- [S25 — corridor VP2](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP2_corridor-holdout-replay-20261127-001/manifest.json)
- [S26 — pipes VP2](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP2_pipes-diverse-replay-20261127-001/manifest.json)
- [S27 — meadow VP2](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP2_meadow-diverse-replay-20261127-001/manifest.json)
- [S28 — office VP2](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP2_office-diverse-replay-20261127-001/manifest.json)
- [S29 — terrace VP2](https://github.com/seaeast2/rgbd_patch_rendering/blob/1fec36f4c41ad7087d72fe316c2ec15a06eb3170/results/VP2_terrace-diverse-replay-20261127-001/manifest.json)
