# 선택적 B4 실험 계획

[실행 결과와 검증 자료](selective_b4_experiment_results.md)

기준: 논문 [010판 §5.3·§5.5 및 부록 A](VP3_thesis-draft-20261127-010/thesis_draft.md), 구현 기준 커밋 `1fec36f4c41ad7087d72fe316c2ec15a06eb3170`.

## 1. 이 실험으로 확인할 것

**분할셀과 렌더링을 그대로 둔 채, 근거가 있는 셀에서만 B4의 원본 관측으로 바꾸면 B4의 색 오차를 줄일 수 있는가?** B3 대비 상대비만 커지는 것으로는 부족하다. 같은 픽셀에서 **새 방식 S4 자체의 색 오차가 거리 기준 B4보다 감소**해야 한다. 원래 B4의 장점이었던 새 영역 채움도 따로 확인한다.

010판의 고정 3DGS에서 B4는 사무실 0250의 오차를 22.10% 줄였지만 사무실 0255와 테라스 0283에서는 각각 15.22%, 16.67% 높였다. 세 사진의 공통 영역은 모두 약 100%였으므로 이 부호 차이를 피복률만으로 설명할 수 없다. 반대로 그 차이가 깊이 부정합 때문이라고 확인된 것도 아니다. 이번 실험은 **입력 영상으로 확인한 깊이 일치가 교체 판단에 실제로 도움이 되는지** 검증한다. 색 편차가 원인이면 깊이 검사만으로는 실패할 수 있다.

이 실험은 지난 거리·신뢰도·입사각 점수 실험과 구분한다. 지난 실험은 *어떤 원본 관측을 가장 높게 평가할지*를 바꾸고, 이번 실험은 **기존 거리 순위로 나온 B3/B4 두 선택을 고정한 채 교체할지**만 바꾼다.

## 2. 비교군과 결정 규칙

| 이름 | 동작 |
| --- | --- |
| B3 | 부모 패치 단위 거리 선택. 해당 자식 셀에 원본 패치가 없으면 가시한 기준(앵커) 관측을 시도 |
| B4 | 분할셀마다 가시 후보 중 거리 순위 1위 선택. 기존 구현 그대로 |
| M4 | B3와 B4가 모두 있고 서로 다르면 거리 이득만 검사. 깊이 검사 효과를 분리하는 대조군 |
| S4 | M4의 거리 검사에 다른 입력 카메라의 깊이 일치 검사를 추가 |

- 같은 관측이면 그대로 둔다. 하나만 가시하면 그 관측을 사용한다. B3가 비어 있고 B4만 있는 경우는 **B4 채움**으로 따로 센다. 둘 다 비어 있으면 그대로 비워 둔다.
- 두 관측이 모두 가시하고 ID가 다르면, `(B3 촬영 카메라 거리 − B4 촬영 카메라 거리) / 입력 카메라 간 거리 중앙값`이 사전 설정한 값 이상인지 본다. S4는 B4 관측의 세계좌표 점을 다른 **입력 카메라**에 투영하고 그 카메라의 고정된 깊이 표본과 일치하는지도 검사한다. 지원량이 부족하거나 깊이 확인에 실패하면 B3를 쓴다.
- 기본 경계값: 정규화 거리 차이 0.02, 상대 깊이 오차 3%, 최소 비교 표본 8개, 최소 깊이 지원 비율 50%(B4 후보의 전체 점 수 대비), 지원된 표본에서 최소 일치율 80%. 이는 미리 정한 시작값이며 결과를 보장하거나 학습한 값이 아니다. 다른 입력 뷰의 표본을 쓰지만 별도의 센서로 검증하는 것은 아니며, **VP1에 들어간 입력 깊이를 재사용한 일관성 신호**다.
- 같은 순위를 쓰면 B3의 부모가 고른 원본 패치가 셀에 실제로 있는 경우 B4도 같은 것을 고른다. 그래서 두 후보가 모두 존재하지만 다른 비교의 대부분은 B3가 앵커로 돌아간 경우인지 먼저 확인한다. 셀 전체를 새로 고르는 실험이 아니다.
- VP1 분할셀, 점과 색, 카메라 자세, 가시 후보, 최근접 점 풋프린트, 고정 3DGS 설정은 변경하지 않는다. 목표 사진 RGB는 오직 평가 때만 읽는다.

## 3. 실행 순서

1. **기준을 먼저 재현한다.** 동일한 VP1 데이터와 포즈로 B3/B4를 실행한다. 사진별 B3∩B4 색 MAE와 각 피복률을 [보관된 표](../results/VP3_eth3d-13-replay-20261127-001/per_target.csv)의 `gaussian` 행과 비교한다. 시작 허용 오차는 각 MAE 0.05, 피복률 0.10%p다. 넘어가면 VP1/포즈 해시와 장비·버전을 먼저 확인하고 이전 수치와 직접 비교하지 않는다.
2. **개발 7장:** 복도(delivery area) 1장, 배관실 3장, 초원 3장. 기본값으로 먼저 실행한다. 값을 바꾸려면 개발 장면에서만 바꾸고 설정, 코드 커밋, 입력 해시, CUDA/gsplat 및 GPU를 남긴다.
3. **평가 6장:** 사무실 3장, 테라스 3장. 평가를 열기 전에 설정을 동결한다. 두 장소의 과거 결과를 보고 이번 가설을 세웠으므로 **후향 진단**이다. 새 연구 주장으로 쓰려면 동일 기준으로 처음 보는 장소에서 추가 검증한다.

### 실험 PC에서 실행

저장소 루트에서 실행한다. GPU 렌더는 기존 VP5 환경의 CUDA 가능한 PyTorch/gsplat이 필요하다. 아래는 복도의 경로 예다. 다른 장소는 `corridor-holdout` 대신 `pipes-diverse`, `meadow-diverse`, `office-diverse`, `terrace-diverse`로 바꾼다. 출력 경로는 새로 만들어야 한다.

```bash
python -m unittest discover -s tests -p 'test_*selective_b4.py' -v

CASE=corridor-holdout
VP0=results/VP0_${CASE}-aligned-20261127-001
VP1=results/VP1_${CASE}-replay-20261127-001
VP2=results/VP2_${CASE}-replay-20261127-001
PATH_JSON="$VP0/camera_path.json"
OUT="results/selective-b4-dev/${CASE}"
mkdir -p "$OUT"

# 사전 확인: VP1 원본 배열, VP0 목표 사진, VP2 기준 버퍼를 실험 PC에서 확인.
ls "$VP1"/{manifest.json,views.json,points.npz,observations.npz,pieces.npz}
ls "$VP0/VP0_gt/000.png" "$VP2"/VP2_{B3,B4}/VP2_buffers/000.npz

# 기준 버퍼가 없다면 기존과 동일한 VP0/VP1 경로를 확인하고 새 경로로 재현한다.
# VP2="$OUT/vp2-baseline"
# python -m experiments.VP2_render.render_patches --patches "$VP1" --path "$PATH_JSON" --b4-score distance --footprint nearest --out "$VP2"

python -m experiments.VP2_render.selective_b4 \
  --patches "$VP1" --path "$PATH_JSON" --point-render "$VP2" --out "$OUT/vp2-S4"

python -m experiments.VP2_render.selective_b4 \
  --patches "$VP1" --path "$PATH_JSON" --point-render "$VP2" --out "$OUT/vp2-M4" --gate margin-only

for ARM in B3 B4 S4 M4; do
  METHOD="$ARM"
  POINT="$VP2"
  if [ "$ARM" = S4 ] || [ "$ARM" = M4 ]; then
    METHOD=B4
    POINT="$OUT/vp2-$ARM"
  fi
  python -m experiments.VP5_gaussian_render.render_gaussians \
    --patches "$VP1" --path "$PATH_JSON" --point-render "$POINT" \
    --method "$METHOD" --footprint source-pixel --scale 1.5 --out "$OUT/gs-$ARM"
done
```

S4/M4의 `--method B4`는 기존 VP5가 읽을 **폴더 이름**이다. 이때 읽는 점 선택 폴더는 각 후보의 `vp2-S4` 또는 `vp2-M4`이고, 기준 B4의 폴더와 다르다. GitHub 체크아웃만으로는 과거에 추적하지 않은 캐시/버퍼가 없을 수 있다. 일부 VP1 매니페스트는 원래 호스트의 절대 경로를 기록한다. 동일 입력을 찾지 못하면 임의 파일로 대체하거나 해시 검사를 끄지 않는다.

평가기에는 장소마다 다음 형태의 항목을 하나씩 넣는다. 개발용과 평가용 JSON을 **따로** 만든다. M4를 넣는 경우 한 JSON에 속한 모든 장소에 넣는다. 경로는 저장소 루트 기준이다.

```json
[
  {
    "scene": "corridor",
    "reference": "results/VP0_corridor-holdout-aligned-20261127-001/manifest.json",
    "B3": "results/selective-b4-dev/corridor-holdout/gs-B3",
    "B4": "results/selective-b4-dev/corridor-holdout/gs-B4",
    "S4": "results/selective-b4-dev/corridor-holdout/gs-S4",
    "M4": "results/selective-b4-dev/corridor-holdout/gs-M4"
  }
]
```

```bash
python -m experiments.VP3_evaluation.evaluate_selective_b4 \
  --cases /path/to/dev_cases.json --out results/selective-b4-dev-metrics
# 설정 동결 후 평가 장소 2개를 별도 JSON으로 입력
# python -m experiments.VP3_evaluation.evaluate_selective_b4 --cases /path/to/eval_cases.json --out results/selective-b4-eval-metrics
```

## 4. 성공·실패 판정

- **주 성공 기준(고정 3DGS):** 모든 비교군이 동시에 그린 픽셀에서 `MAE(B4) − MAE(S4)`가 장소 균등 평균(장소 내 사진 평균 후 장소 평균)으로 **0.25 이상**이어야 한다. 단위는 RGB 채널당 8비트 값이다. 각 사진의 공통 영역이 **화면의 50% 이상**, B4 대비 S4 피복률 손실이 **2%p 이내**여야 한다. 이 기준은 점 렌더의 공통 마스크에 적용하지 않는다. 공통 영역이 부족한 사진을 조용히 빼지 않는다.
- **진단 목표:** 같은 마스크에서 0250의 B3 대비 MAE 이득을 **75% 이상 보존**하고, 0255·0283 각각에서 기존 B4의 B3 대비 추가 오차를 **절반 이상 줄이는지** 본다. 예: 0250의 유지 비율은 `(MAE(B3) − MAE(S4)) / (MAE(B3) − MAE(B4))`다. 원래 부호가 공통 마스크에서 재현되지 않으면 이 비율은 적용하지 않고 그대로 기록한다.
- **깊이 항의 가치:** `MAE(M4) − MAE(S4)`가 양수인지, 피복률 손실이나 단순히 교체를 전부 막아서 얻은 결과는 아닌지 본다. S4가 B3 수준으로 돌아가 0250의 이득도 잃거나, M4보다 낫지 않으면 깊이 검사가 유효한 추가 기여라고 주장하지 않는다.
- **보조 지표:** 결과 CSV의 피복률, 미표시 픽셀에 255를 부과한 전체 화면 MAE, 기존 B3∩B4 MAE, 두 기준군의 주 기여 촬영본이 다른 픽셀의 오차, 실제로 B4를 유지한 교체 셀과 B4만 채운 셀 수를 함께 본다. 촬영본이 달라졌다는 사실만으로 원인을 확정하지 않는다.
- GPU 실험 결과는 실험 PC에서 실제로 실행한 뒤 기록한다. 이 계획에는 새로운 장면 측정값을 포함하지 않는다.

## 5. 결과 파일과 현재 검증 범위

- S4/M4의 `selection.csv`에는 B3와 B4가 다른 셀, 앵커 대체, B4 단독 채움, 거리 탈락, 깊이 표본 부족, 깊이 불일치, B4 교체 수를 프레임별로 남긴다. 각 셀의 두 선택 ID와 판정 근거는 `VP2_B4/VP2_buffers/*.npz`에 있다.
- `per_target.csv`와 `summary.json`에 사진별 측정값, 장소 균등 평균, 성공 기준 통과 여부와 입력 해시를 기록한다. 위 복도 한 장소 JSON은 사용 예일 뿐이다. 최종 판정에는 지정된 평가 2개 장소와 사진 6장을 전부 넣는다.
- CPU 합성 검사에서는 기존 선택 재현, 기준 버퍼 변경 거부, 깊이 일치·불일치·표본 부족, B4 단독 채움, 공통 마스크 MAE와 장소 균등 집계를 검증했다. 실제 ETH3D 색 오차나 GPU 렌더 결과는 아직 없다.
