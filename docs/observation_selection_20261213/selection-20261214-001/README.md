# 실험 9 · 정답 사진 없이 분할셀의 관측 선택

[계획서](../selection_study.md) · [9A 합성 검산](synthetic/RESULTS.md) · [전체 보고서와 대표 그림](real/RESULTS.md) · [검증 기록](real/verification.json) · [집계 CSV](real/summary.csv)

**거리 방식 D보다 빈 곳을 줄이는 데는 도움이 됐다. 색 오차 개선은 사무실에 의존했고, 전체 이웃 대비 경계 오차는 커졌다.** 기본 조합 F는 깊이와 색이 다른 후보, 피복이 작은 후보를 한 번에 제외하고 나머지 중 가까운 촬영본을 고른다. 5개 장소에 같은 가중치를 줬다.

| ETH3D 13개 시점 | D | F | 개선 / 동률 / 악화 |
|---|---:|---:|---:|
| 소유 셀이 고정된 영역 M의 MAE ↓ | 19.51124 | 19.21443 | 6 / 0 / 7 |
| 전체 피복률 ↑ | 73.93440% | 75.36710% | 9 / 0 / 4 |
| 구멍 포함 비용 L64 ↓ | 23.31400 | 22.21241 | 9 / 0 / 4 |
| 두 화면의 공통 영역에서 전체 이웃 대비 경계 오차 S ↓ | 5.01997 | 5.16768 | 3 / 0 / 10 |

## 개선과 손실이 나타난 곳

- **9B**에서 색 일관성 C만 단독으로 사용하면 M의 MAE가 D보다 0.31860 감소했다. 전체 렌더링에서는 피복률이 68.26851%로 낮아지고 L64가 26.83347로 높아졌다. 기하 일관성 G와 색 일관성 C의 적용 범위는 M2 셀의 28.88%, 면적의 72.13%였다. 깊이 신뢰도 Q도 실행했고 M의 MAE가 D보다 0.94235 증가했다.
- **9C**에서 F는 거리 선택과 오라클의 차이 2.83765 중 **10.46%**를 회수했다. M에서 선택이 바뀐 시점별 셀 2,840건 중 1,320건 개선, 28건 동률, 1,492건 악화였다. 장소 균등 평균으로 환산한 MAE 이득은 0.62421, 손실은 0.32739였다. M2에서 셀당 최적 일치율은 43.49039%에서 41.90637%로 하락했다. 복구 후에도 최적 후보를 모두 잃은 비율은 M2 전체 셀의 25.81382%, 실제 제외가 남은 셀의 46.63446%였다.
- **9D**에서 두 방식이 함께 그린 영역의 MAE는 평균 0.23941 감소했다. 사무실을 제외하면 M의 MAE는 0.17124, 공통 MAE는 0.22300 증가했다. 이때도 피복률은 1.40789%p 상승했고 L64는 0.68133 감소했다. 전체 다섯 장소에서 구멍 비용을 32와 128로 바꿔도 F의 평균 L은 각각 0.52912, 2.24652 낮았다.
- **경계**에서 한 번에 발생한 평균 오차 J는 31.23999에서 30.53624로 감소했다. 출처가 다른 이웃의 비율 R은 15.59381%에서 16.37780%로 증가했다. 두 효과를 합친 S가 0.14772 증가했다.
- **부모와 비교**하면 F의 M MAE는 P+보다 0.02295 높고 PF보다 0.75287 낮았다. F와 P+만의 공통 영역에서도 F의 MAE가 0.01568 높았다. F의 L64는 P+보다 0.97369, PF보다 0.40307 낮았다. PF와 F는 의사결정 절차도 달라 이 차이를 선택 단위만의 효과로 해석할 수 없다.

주 비교와 임계값은 계획대로 유지했다. 여러 번 평가한 13개 시점에서 얻은 탐색 결과다. 미사용 영상의 성능이나 깊이 정확도 개선으로 일반화할 근거는 없다.

![방법별 고정 영역 오차와 회수율](real/fixed.png)

[후보 수별 최적 일치율과 적용률](real/candidates.png) · [이득과 손실](real/tradeoffs.png) · [피복과 공통 MAE](real/render.png) · [복도 0700 확대](real/corridor/0700/crop.png) · [사무실 0255 확대](real/office/0255/crop.png)

## 정답을 분리한 절차

1. 입력 전용 [선택 코드](../selection_rules.py)는 VP1 입력을 담은 Store, 검증된 입력 신뢰도, 목표의 camera·k·e·shape만 받는다. 목표 RGB나 시점 ID 같은 필드가 있으면 거부한다. 셀 안의 공통 투영 T와 합집합 B는 다른 셀과 경쟁하기 전에 계산했다.
2. 원래 정답, 검은 정답, 시드 9로 픽셀 순서를 섞은 정답을 평가 측에 두고 세 번 실행했다. 모든 시점에서 점수·제외·선택 배열과 20개 방법의 승자·마스크·RGB 해시가 일치했다. [전체 선택 저장](real/frozen.json) 후에만 정답으로 평가했다.
3. 실험 8 재현 468개 값은 모두 일치했다. [독립 검사](../audit_selection.py)에서 저장한 선택으로 화면 260개를 다시 렌더링하고 집계 79,464행을 다시 계산했다. 본 실행 후 [추가 검사](../check_selection_scores.py)에서 2,182개 셀의 후보 7,400건을 표본 대조했다. 점수 최대 차이는 1.42×10⁻¹⁴였다. 2,316개 부모 결정에서 PF의 최소 벌점도 확인했다. [추가 검증 결과](score_check.json)
4. Q는 [캐시 생성 코드](https://github.com/seaeast2/vggt_omega_adop/blob/c8ba93fe82a7ab66f143f9db5134537eb292d5e5/experiments/single_view_grouping/infer.py#L81-L97) 해시를 확인했다. [공동 추론 헤드](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/vggt_omega/models/heads/dense_head.py#L145-L158)와 [전체 촬영본 필터](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/visual_util.py#L36-L55)를 근거로 원시 깊이 신뢰도의 큰 값을 우선했다. 25장 모두 캐시와 VP1의 픽셀, RGB, 복원 좌표가 일치했다.

## 재현과 자료

`run.json`의 기준 커밋은 계획서를 받은 시점이다. 실행한 소스 사본과 SHA-256은 ZIP에 있다. 재실행 시 기존 VP0·VP1과 실험 8의 기준 CSV가 필요하다. ZIP에는 외부 원본 데이터나 가상환경을 넣지 않았다.

```bash
set -e
D=docs/observation_selection_20261213
P=results/observation-selection-20261214-001/venv/bin/python
R=results/selection-20261214-001
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" "$D/run_study.py" --check --scenes corridor office pipes meadow terrace
"$P" "$D/test_selection.py"
"$P" "$D/run_selection.py" --synthetic --out "$R/final"
"$P" "$D/run_selection.py" --real --scenes corridor office --out "$R/pilot"
"$P" "$D/run_selection.py" --real --scenes corridor office pipes meadow terrace --out "$R/final"
A=$(find "$R/final" -maxdepth 1 -type d -name 'selection_results_*' | sort | tail -1)
"$P" "$D/audit_selection.py" "$A"
"$P" "$D/check_selection_scores.py" "$A"
```

Drive 폴더 `GradResearch/rgbd_patch_rendering/selection-20261214-001`에 합성·본 실행 ZIP과 각각의 SHA-256을 저장했다. 시점별 selection.npz에 점수와 선택이 있다. reason은 비트 1·2·4가 각각 G·C·H를 뜻하며 excluded는 복구 후 제외 여부다. evaluation.npz에 정답 비용, 오라클, U·M·M2와 승자 인덱스가 있다. hashes.json은 각 ZIP 내부 파일에 대응하고 [SHA256SUMS](SHA256SUMS)는 이 저장소의 결과 폴더에 대응한다.
