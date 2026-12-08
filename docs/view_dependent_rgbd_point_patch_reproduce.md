# RGB-D 포인트 패치 실험 재현

실행 계획은 [논문 실행 계획](view_dependent_rgbd_point_patch_thesis_plan.md), 결과와 해석은 [논문용 실행 보고서](../results/VP3_thesis-report-20261127-001/report.md)에 있다. 아래 명령은 저장소 루트에서 실행한다. 동일 실행은 새 번호로 저장한다. 기존 `manifest.json`과 결과 파일을 실행 설정 및 참조 기준으로 사용한다.

## 과분할 수정 후 논문 재실험

[논문 010판](VP3_thesis-draft-20261127-010/thesis_draft.pdf)의 출발점은 동결된 VP0이다. 원본 RGB, 추론한 깊이와 자세, 홀드아웃 분리 및 경로는 그대로 쓰고 VP1부터 다시 계산했다. 주 비교는 양쪽 모두 같은 면적 투영 패치(깊이 임계값 5%)를 읽는다. 3% 민감도 실험과 점 대응 과분할 대조군은 별도 폴더에 저장한다. [실행별 입력·결과 검증 기록](../results/VP3_footprint-rerun-20261127-001/summary.json)

아래 예의 실행 번호는 새 결과를 위한 것이다. 같은 번호로 이어서 실행하면 완료 표시가 있는 작업을 재사용한다. GPU 단계는 아래의 호스트 GPU 환경을 사용한다.

```bash
export REPLAY_TAG=20261127-902
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=.:../vggt_omega_adop/.venvs/sg-analysis
py=../vggt_omega_adop/.venvs/w0-py311/bin/python
"$py" -m experiments.VP3_evaluation.replay_footprint --workers 2 prepare
"$py" -m experiments.VP3_evaluation.replay_footprint --workers 2 render
"$py" -m experiments.VP3_evaluation.replay_footprint --workers 2 controls
export PYTHONPATH=/tmp/rgbd-vp5-deps:$PYTHONPATH
export TORCH_EXTENSIONS_DIR=/tmp/rgbd-vp5-torch TORCH_CUDA_ARCH_LIST=12.0
"$py" -m experiments.VP3_evaluation.replay_footprint gpu
"$py" -m experiments.VP3_evaluation.replay_footprint_checks 1 aggregate
"$py" -m experiments.VP3_evaluation.replay_control_checks
"$py" -m experiments.VP3_evaluation.replay_footprint_checks 1 floor-near floor-wide
"$py" -m experiments.VP3_evaluation.ply_overlay \
  --patches "results/VP1_corridor-holdout-replay-$REPLAY_TAG" \
  --path results/VP0_corridor-holdout-aligned-20261127-001/camera_path.json \
  --out "results/VP3_corridor-ply-overlay-replay-$REPLAY_TAG"
```

PLY는 복도의 입력 사진 다섯 장에서 얻은 모든 점의 XYZ와 RGB를 한 파일에 저장한다. 그림 1-1의 두 시점은 내보낸 PLY를 다시 읽어서 그린다. 확대 영역의 중복 촬영본 수는 보존한 원본 점 인덱스로 별도로 계산한다. [캡처와 확대 영역](VP3_thesis-draft-20261127-004/corridor_pointmaps_ply.png)

## Python 점 렌더러

복도 개발 경로는 0701·0702를 사용한다. 이미 생성된 [VP0 경로](../results/VP0_corridor-20261127-001/camera_path.json)를 사용해도 된다. 아래의 Python은 NumPy, SciPy, Pillow가 필요하다. 실제 홀드아웃의 RGB+D 재분할은 참고 저장소의 기존 그래프 환경과 검증된 그래프 설정을 사용한다.

```bash
export OPENBLAS_NUM_THREADS=1
repo=../vggt_omega_adop
py="$repo/.venvs/w0-py311/bin/python"
cache="$repo/results/single_view_grouping/eth3d-delivery-corridor"
v0=results/VP0_corridor-20261127-901
v1=results/VP1_corridor-20261127-901
"$py" -m experiments.VP0_data.freeze_manifest --scene corridor \
  --joint-cache "$cache"-SG-MV0-20261127-001 --out "$v0"
"$py" -m experiments.VP1_patches.build_patches --manifest "$v0/manifest.json" \
  --grouping "$cache"-SG-MV1-20261127-001 --intersection footprint --out "$v1"
"$py" -m experiments.VP2_render.render_patches --patches "$v1" --path "$v0/camera_path.json" \
  --out results/VP2_corridor-B3B4-20261127-901
"$py" -m experiments.VP2_render.render_controls --manifest "$v0/manifest.json" \
  --path "$v0/camera_path.json" --frozen-voxel results/VP2_corridor-baselines-20261127-001/manifest.json \
  --out results/VP2_corridor-controls-20261127-901
```

합성 장면은 `experiments.VP0_data.synthetic`으로 생성한다. `build_patches`에는 매니페스트와 `--intersection footprint`를 전달한다. B0·B1·B2·B5와 B3·B4의 렌더 폴더를 `experiments.VP3_evaluation.evaluate`에 `--rendered`로 각각 전달하고, 합성 VP0 매니페스트를 `--references`로 전달한다. 실제 사진은 `evaluate_real`에 같은 방식으로 전달한다. `--footprint 2x2` 민감도 비교를 할 때는 두 렌더 명령 모두에 이 옵션을 적용한다.

`build_patches --intersection footprint`는 **원본 패치 영역을 투영한 뒤 상대 카메라의 원본 패치와 교차**하는 실험 모드다. 원본 이미지에서 같은 패치에 속하고 깊이가 비슷한 이웃 표본을 삼각형으로 이은 뒤 투영 면적을 구한다. 상대 카메라 깊이와 맞는 앞면 영역에서 원본 라벨을 교차한다. 삼각형은 교집합을 구하는 데 쓰며, 출력 관측에는 실제 입력 점만 저장한다. `--intersection point`는 기존 점 대응 기반 교차를 재현한다. 차이는 [복도 바닥 비교판](../results/VP3_corridor-floor-near-footprint-20261127-001/comparison.png)에서 확인할 수 있다.

실제 홀드아웃은 `prepare_holdout`으로 동결하고, `input_frames.json`만 참고 저장소의 `infer.py --joint`에 전달한다. 추론은 호스트 GPU에서 실행한다. 이어서 `align_holdout`에 동결 매니페스트와 입력 전용 추론 폴더를 전달한다. 정렬 통과 후 `build_patches --grouping-code … --graph-policy …`로 새 캐시의 네이티브 분할을 만든다. 실제 실행에 사용한 사진, 체크포인트, 그래프 설정과 해시는 [VP0 홀드아웃](../results/VP0_corridor-holdout-aligned-20261127-001/manifest.json), [VP1 홀드아웃](../results/VP1_corridor-holdout-20261127-001/manifest.json), [호스트 추론](../results/VP0_corridor-holdout-inference-20261127-001/inference.json)에 기록했다.

## C++ 검증과 뷰어

```bash
cmake -S experiments/VP4_cpp_renderer -B /tmp/rgbd-vp4-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/rgbd-vp4-build -j 4
"$py" -m experiments.VP4_cpp_renderer.verify --binary /tmp/rgbd-vp4-build/vp4_renderer \
  --patches results/VP1_corridor-20261127-003 \
  --path results/VP0_corridor-20261127-001/camera_path.json \
  --reference-b0 results/VP2_corridor-b0-20261127-001 \
  --reference-b4 results/VP2_corridor-buffers-20261127-001/VP2_B4 \
  --out results/VP4_corridor-cpu-20261127-901
```

X11 화면이 있는 호스트에서 다음 명령으로 뷰어를 연다.

```bash
native=results/VP4_parity-replay-20261127-001
/tmp/rgbd-vp4-build/vp4_renderer "$native/B4.scene" view \
  "$native/viewer_camera.json" --compare "$native/B0.scene"
```

좌우 방향키는 프레임 이동, Space는 재생, Home은 처음으로 이동한다. W/A/S/D와 Q/E는 카메라 이동, I/J/K/L은 회전, Tab은 B0·B4 전환이다. 1–6은 RGB·깊이·관측 ID·커버리지·경계·패치 색상, P는 현재 카메라 저장이다. 패치 색상에서 B4의 같은 공통 조각은 선택된 촬영 관측이 바뀌어도 같은 색을 유지한다. B0에는 공통 조각이 없어 투영된 픽셀을 회색으로 표시한다. 저장한 카메라는 `experiments.VP0_data.stress_path --from-camera`로 경로 매니페스트화할 수 있다.

B4 점 렌더링의 RGB 화면에는 원본 카메라 색을 기본으로 35% 섞는다. C로 원본 카메라 색과 분할셀 고정 색을 전환하고, O로 오버레이를 켜거나 끈다. 화면 아래에는 현재 표시 모드와 단축키가 나온다. 3은 원본 카메라별 단색을 표시하고, 6은 분할셀별 고정 색을 표시한다. 복도에서는 Home을 누른 뒤 Space로 경로를 재생하면 원본 카메라별 색의 분포가 바뀌는 것을 볼 수 있다. 마우스 오른쪽 버튼을 누른 채 드래그하면 시점이 회전한다. 이 상태에서 W/A/S/D를 누르고 있으면 현재 시점 기준으로 전후좌우로 계속 이동하고, Q를 누르면 하강하고 E를 누르면 상승한다.

대화형 뷰어는 장면의 Y축을 카메라의 수평 기준으로 사용한다. 마우스로 좌우와 위아래를 볼 수 있으며, 화면의 좌우 기울기는 고정된다. 검증과 벤치마크는 장면 파일에 기록된 경로 자세를 사용한다.

B4 뷰어는 공통 조각의 AABB로 만든 BVH를 이용해 화면에 들어올 후보를 찾는다. `--linear-scan`을 주면 전체 관측 순회로 돌아간다. 두 모드는 동일한 관측 선택 및 깊이 판정 규칙을 사용한다. 다음 명령은 같은 C++ 빌드와 같은 경로에서 두 모드의 출력 일치를 확인한 뒤 속도를 잰다.

```bash
"$py" -m experiments.VP4_cpp_renderer.benchmark_bvh --binary /tmp/rgbd-vp4-build/vp4_renderer \
  --patches results/VP1_corridor-20261127-003 \
  --path results/VP0_corridor-20261127-001/camera_path.json \
  --out results/VP4_corridor-bvh-20261127-901
```

X11 화면 표시를 포함해 따로 측정하려면 `--screen`을 추가하고 호스트 디스플레이에서 실행한다.

## 호스트 GPU의 3DGS 환경과 초기 실행 재현

이 실행은 gsplat 1.5.3, Torch 2.15.0+cu132, CUDA 툴킷 13.5, RTX 5060의 `sm_120`을 사용했다. 별도 임시 패키지 경로에서 `gsplat==1.5.3`과 `rich==14.2.0`을 설치한다. 사용한 gsplat 휠 SHA-256은 `515a3773641f5e7f7717acab6276c0b1d6dbcad087b7968ca653337c3189a982`다.

```bash
"$py" -m pip install --target /tmp/rgbd-vp5-deps 'gsplat==1.5.3' 'rich==14.2.0'
export PYTHONPATH=/tmp/rgbd-vp5-deps
export TORCH_EXTENSIONS_DIR=/tmp/rgbd-vp5-torch
export TORCH_CUDA_ARCH_LIST=12.0
export FAST_COMPILE=1 MAX_JOBS=3
VP5_PYTHON="$py" bash experiments/VP5_gaussian_render/run_fixed.sh 20261127-901
"$py" -m experiments.VP5_gaussian_render.optimize \
  --patches results/VP1_corridor-holdout-20261127-001 \
  --reference results/VP0_corridor-holdout-aligned-20261127-001/manifest.json \
  --point-render results/VP2_corridor-holdout-B3B4-20261127-001 \
  --out results/VP5_corridor-holdout-optimized-20261127-901
```

`evaluate_gaussians`에 점 렌더, 고정 Gaussian, 선택적으로 최적화 Gaussian 폴더와 VP0 참조를 전달하면 동일 관측 여부와 화질을 대조한다. 3DGS 훈련과 렌더를 마친 뒤 CPU에서 실행하면 된다.

### 복도 C++ 뷰어에서 3DGS 전환

위에서 빌드한 C++ 뷰어와 호스트 CUDA 환경을 사용한다. 아래 예시는 [준비된 복도 전진 경로와 Gaussian 데이터](../results/VP5_corridor-gaussian-viewer-data-20261127-004/manifest.json)를 연다. `G`로 B4 RGB 화면을 점과 3DGS 사이에서 전환한다. 기본은 점 모드이고, 시작부터 3DGS를 사용하려면 `--gaussians-on`을 추가한다. 처음 켤 때 CUDA 렌더러를 초기화하고, 이후 전환에서는 같은 프로세스를 재사용한다. 뷰어 제목에 현재 모드가 표시된다. 2–6 진단 화면은 점 렌더 기준이며, 1로 돌아오면 앞서 사용한 RGB 모드가 표시된다.

```bash
py=../vggt_omega_adop/.venvs/w0-py311/bin/python
native=results/VP5_corridor-gaussian-viewer-data-20261127-004
session=results/VP5_corridor-gaussian-viewer-session-20261127-901
mkdir -p "$session"
export PYTHONPATH=/tmp/rgbd-vp5-deps
export TORCH_EXTENSIONS_DIR=/tmp/rgbd-vp5-torch TORCH_CUDA_ARCH_LIST=12.0
export FAST_COMPILE=1 MAX_JOBS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/tmp/rgbd-vp4-build/vp4_renderer "$native/B4.scene" view "$session/camera.json" \
  --gaussian-python "$py" --gaussian-data "$native/gaussians.npz"
```

다른 경로로 실행할 때는 `experiments.VP5_gaussian_render.prepare_viewer`에 VP1 결과, VP0 카메라 경로, 새 출력 폴더를 전달한다. 같은 실행에서 생성한 `B4.scene`과 `gaussians.npz`를 함께 사용한다.

```bash
"$py" -m experiments.VP5_gaussian_render.prepare_viewer \
  --patches results/VP1_corridor-native-footprint-20261127-001 \
  --path results/VP0_corridor-forward-20261127-001/camera_path.json \
  --alternate-path-manifest results/VP0_corridor-forward-20261127-001/manifest.json \
  --out results/VP5_corridor-gaussian-viewer-data-20261127-901
```

두 모드는 카메라가 움직일 때 같은 BVH와 패치 선택으로 관측을 갱신한다. 3DGS 모드는 관측점마다 패치 평균 법선에 맞춰 배치한 고정 Gaussian을 CUDA에서 합성한다. 기본값은 `--footprint source-pixel --scale 1.5`다. 촬영 픽셀이 패치의 접평면에 덮는 방향과 크기로 Gaussian을 초기화한다. 각도에 따른 크기 보정은 축별 6배로 제한한다. `--footprint uniform`은 접평면에서 두 축에 동일한 표준편차를 적용한다. 커버리지는 합성 알파가 0.5 이상인 픽셀 비율이다. 복도 가장 깊은 시점에서 바닥과 천장에 남은 틈은 [같은 시점 비교판](../results/VP5_corridor-gaussian-toggle-20261127-004/comparison.png)에서 확인할 수 있다.

### 원본 패치와 교집합 조각의 선택 비교

B3와 B4에 같은 VP1 테이블, 관측별 법선, 가시성 검사 및 카메라 거리 순위를 적용한다. B3는 부모 패치마다 원본 관측을 정하고, 해당 관측이 없는 조각에는 앵커를 사용한다. B4는 교집합 조각마다 관측을 고른다. 아래 예시는 동결한 복도 홀드아웃 0700을 사용하고, 3DGS 단계는 앞 절의 호스트 CUDA 환경에서 실행한다. [실험 결과 요약](../results/VP3_selection-granularity-20261127-001/summary.json)

```bash
holdout=results/VP0_corridor-holdout-aligned-20261127-001
patch=results/VP1_corridor-holdout-selection-granularity-20261127-001
tag=20261127-901
point="results/VP2_corridor-holdout-selection-granularity-$tag"
"$py" -m experiments.VP2_render.render_patches --patches "$patch" \
  --path "$holdout/camera_path.json" --out "$point"
for method in B3 B4; do
  "$py" -m experiments.VP5_gaussian_render.render_gaussians --patches "$patch" \
    --path "$holdout/camera_path.json" --point-render "$point" --method "$method" \
    --footprint source-pixel --scale 1.5 \
    --out "results/VP5_corridor-holdout-selection-granularity-$method-$tag"
done
"$py" -m experiments.VP3_evaluation.selection_granularity \
  --path "$holdout/camera_path.json" --reference "$holdout/manifest.json" --point "$point" \
  --b3 "results/VP5_corridor-holdout-selection-granularity-B3-$tag" \
  --b4 "results/VP5_corridor-holdout-selection-granularity-B4-$tag" \
  --out "results/VP3_corridor-holdout-selection-granularity-$tag"
```

홀드아웃 패치 재생성에는 `build_patches --intersection footprint`와 앞 절의 동결 그래프 설정을 사용한다. 이 실행의 그래프 모듈은 `PYTHONPATH=../vggt_omega_adop/.venvs/sg-analysis`로 불러왔다. 합성 대조군은 `synthetic --case aligned`, `--case crossed`, `--case crossed --anchor-color-bias 35`, `--case angled`로 만들고, VP1에서 모두 `--intersection footprint`를 사용한다. 합성 3DGS에는 `--evaluation-reference`로 VP0 매니페스트를 전달해 표면 ID를 저장한다. 복도 전진 경로는 `render_patches`에서 해당 경로의 `--alternate-path-manifest`를 지정하고, 평가에는 `--reference`를 생략한다.

### 실내외 홀드아웃 확장

복도 0700에 사무실·배관실·초원·테라스의 보정 사진을 각각 세 장씩 추가했다. 원본 ETH3D undistorted DSLR 아카이브는 `data/VP0_eth3d-diversity-20261127-001`에 풀었다. `prepare_holdout --scene <scene> --dataset <scene-directory>`로 영상 크기가 같고 공가시성이 높은 후보에서 입력 5장과 홀드아웃 3장을 동결한다. 렌더링 전에 보정 트랙만 사용해 분할을 정한다. 사무실 0220은 앞선 개발 시연에 쓰였으며, 이번 실험의 입력 추론과 패치 생성에서는 제외했다. [ETH3D 데이터셋](https://eth3d.ethz.ch/datasets)

`input_frames.json`만 호스트 VGGT-Ω 공동 추론에 전달한 뒤 `align_holdout`으로 보정한다. 이후 위의 VP1·VP2·VP5·VP3 명령을 동일 설정으로 반복한다. `experiments.VP3_evaluation.diverse_holdouts`에 장소마다 `--case <scene> <aligned-manifest> <VP3-evaluation-dir>`를 전달하면 시점별 CSV와 장소 균등 평균을 얻는다. 지표 정의는 폴더의 매니페스트를 따른다. [13장 결과](../results/VP3_eth3d-diverse-holdouts-20261127-001/summary.json) · [장소별 비교판](../results/VP3_eth3d-diverse-holdouts-20261127-001/comparison.png)

## 최종 확인

```bash
"$py" -m experiments.VP3_evaluation.audit_thesis --out results/VP3_thesis-audit-20261127-901
MPLBACKEND=Agg ../vggt_omega_adop/.venv-w3/bin/python \
  -m experiments.VP3_evaluation.thesis_figures --out results/VP3_thesis-figures-20261127-901
```

`audit_thesis`는 이 보고서에 연결된 실행 묶음을 확인한다. 새 실험 전체를 실행하는 스크립트와 구별한다.

## 뷰포트와 원본 깊이맵의 분할셀 선택을 함께 보기

복도 원본 0697, 0698, 0699, 0701, 0702의 촬영 자세를 차례로 지나는 경로다. 위 왼쪽은 B4 점 렌더링이고 위 오른쪽은 최종 픽셀을 그린 원본 카메라 색이다. 아래 다섯 깊이맵은 같은 시점에서 선택된 분할셀의 원본 픽셀을 카메라 색으로 표시한다. 선택된 분할셀 가운데 화면 밖으로 나가거나 다른 표면에 가려지는 부분은 아래에만 나타날 수 있다. [동영상](../results/VP3_corridor-source-depth-selection-20261130-002/selection.webm) · [중간 시점](../results/VP3_corridor-source-depth-selection-20261130-002/preview.png) · [프레임별 선택 개수와 화면 점유 픽셀 수](../results/VP3_corridor-source-depth-selection-20261130-002/per_frame.csv)

저장소 루트에서 다음 명령으로 대화형 뷰어를 실행한다. 슬라이더로 촬영 경로를 따라 이동하고, W/S로 전후 이동, A/D로 좌우 이동, Q/E로 회전한다. R을 누르면 슬라이더가 가리키는 자세로 돌아온다. 카메라를 움직일 때마다 C++ 렌더러가 법선과 시야 검사를 거친 후보에서 분할셀별 B4 관측을 다시 선택한다.

```bash
cmake -S experiments/VP4_cpp_renderer -B /tmp/rgbd-vp4-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/rgbd-vp4-build
../vggt_omega_adop/.venvs/w0-py311/bin/python -m experiments.VP3_evaluation.source_selection_viewer \
  --binary /tmp/rgbd-vp4-build/vp4_renderer --live
```

동영상을 재생성하려면 `--live`를 `--out results/VP3_corridor-source-depth-selection-<새 실행 ID>`로 바꾼다. 동영상 인코딩은 GStreamer의 rawvideoparse, videoconvert, vp8enc, webmmux를 사용한다. 같은 폴더의 `choices.npz`에는 프레임별·분할셀별 선택 관측 ID가, `camera_path.json`에는 각 프레임의 카메라 행렬이 저장된다.
