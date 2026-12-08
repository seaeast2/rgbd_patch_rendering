# 관측 점수 실험 코드의 실제 검증 기록

검증일: 2026-12-04 (한국 시간)  
기준 저장소: `seaeast2/rgbd_patch_rendering`  
기준 커밋: `1fec36f4c41ad7087d72fe316c2ec15a06eb3170`

## 1. 완료한 것과 수행하지 않은 것

**완료:** 소스·기존 실험 감사, 점수 분해/공통 적용 코드, 평가·요인 분석 코드, 개발/평가 잠금 실행기, 실제 데이터 경로·해시 설정, MD 계획서, CPU 기능 검사.

**미수행:** 실제 5장소의 새 점수 렌더링, 고정 3DGS의 새 GPU 실행, 개발 정책 선택, 평가 사진의 새 색 오차·피복률 측정, 새 성능 개선 주장.

문서의 office 0250/0255와 terrace 0283 수치는 기존 `VP3_eth3d-13-replay-20261127-001/per_target.csv`를 읽어 확인한 값이다. 새로운 실험 결과로 제시하지 않았다. 테스트에서 만든 임시 배열·이미지는 소프트웨어의 동작을 검사하기 위한 자료이며 실제 ETH3D 또는 GPU 측정 결과가 아니다.

## 2. 실제 실행 환경

| 항목 | 이번 CPU 검증 환경 |
|---|---|
| Python | 3.12.16 |
| NumPy | 2.3.5 |
| SciPy | 1.17.0 |
| Pillow | 13.0.0 |
| Torch | 이 환경에 없음 |
| gsplat | 이 환경에 없음 |

이 환경을 010판의 GPU 실험 환경과 동일하다고 주장하지 않는다. 실제 실험에는 원본 데이터와 기존 GPU 환경이 필요하며, 실행기는 개발/평가의 환경 지문을 잠금으로 비교한다. 실제 GPU 실행 경로의 수치적 재현성과 실행 시간은 이번 CPU 검사로 검증할 수 없다.

## 3. 실행한 자동 검사

```bash
python -m unittest discover -s tests -v
```

결과: **29개 검사 통과**.

| 묶음 | 개수 | 실제 확인 범위 |
|---|---:|---|
| `test_observation_scoring.py` | 8 | 기존 복합 점수의 산술 일치, 8요인 mask, target/source 각도 구별, 결측 정책, 모든 점의 원본 패치 매핑, 변조 거부, D-only 기존 렌더러와의 일치 |
| `test_evaluate_observation_scores.py` | 11 | 전체 정책 공통 마스크, 0 분모·빈 영역, 주효과·상호작용, 결측 전파, source/target 중복 거부, 파일 변조 거부, Gaussian 누락/설정/버전 불일치 거부 |
| `test_observation_score_study.py` | 10 | 전체 장소 분리, 8조건 고정, 불완전/중복/잘못된 분할 행 거부, 장소 균등 집계, 피복률 기준, 정책 잠금, 특징 전체 결측 중단, 요인 효과의 장소 균등 집계 |

가장 중요한 호환성 검사는 다음과 같다. 작은 임시 관측·분할셀 자료를 만든 후 새 `observation_scoring.run(weights=(1,0,0))`과 기존 `render_patches.main()`을 각각 실제 CPU 실행했다. **B3 및 B4의 출력 RGB와 기존 모든 버퍼 배열이 정확히 일치**했다. 입력 파일 해시도 변하지 않았다. 이는 해당 구성 자료에서의 동작 일치이며, 실제 데이터 전 범위에 대한 실측 결과는 아니다. 실제 D-only 실행 중에도 저장 선택·fallback 배열을 기존 거리 선택과 다시 비교한다.

Gaussian 평가 인터페이스 검사는 올바른 형식의 임시 저장 배열과 `synthetic-fixture` 실행 버전으로 수행했다. CUDA rasterizer를 실행한 검사가 아니다. GPU 결과가 없는 일반 평가 명령은 실패해야 하며, `--point-only`는 `passed_point_only` 및 `gaussian_execution=not_run`으로 구분되는 것도 확인했다.

새 모듈에 대한 `compileall`과 `git diff --check`도 정상 종료했다. 이러한 검사는 성능 실험을 대체하지 않는다.

## 4. 실제 데이터 사전 검사

실행 명령:

```bash
python -m experiments.VP3_evaluation.run_observation_score_study \
  --config experiments/VP3_evaluation/configs/observation_score_ablation.json \
  preflight --split all --out /tmp/observation_score_preflight.json
```

실제 저장 위치는 작업 폴더의 `observation_score_preflight.json`이었다. 위 명령은 다른 환경에서 재실행하기 위한 경로 예시다.

실제 결과는 `status=blocked`, 종료 코드 2였다.

| 항목 | 관측한 상태 |
|---|---|
| 확인 가능한 파일 | 28개; 검증한 해시의 불일치 없음 |
| 누락 파일 | 58개 |
| 누락 Python 모듈 | `torch`, `gsplat` |
| 원본 `.npz` | 체크아웃에 없음 |
| 실제 화질 실험 | 시작하지 않음 |

58개 누락 항목은 장소별 `points.npz`·`observations.npz`·`pieces.npz` 15개, 원래 호스트 절대 경로의 VP0 매니페스트 5개, 원본 예측 NPZ 25개, 평가 PNG 13개에 해당한다. 체크아웃에 상대 경로 매니페스트가 있어도 원래 절대 경로가 존재하지 않으면 별도 누락으로 기록된다.

따라서 새로운 C/A/DC/DA/CA/DCA 성능 표, 개발 우승 정책, office/terrace의 새 개선율은 생성하지 않았다.

## 5. 명령 생성 및 독립 검토

`plan --split development`를 실행해 실제 인수 배열의 구성을 확인했다. 개발 장면마다 통계 생성 1회, 점수/점 선택 8회, B3/B4 Gaussian 16회가 계획되며, 실제 실행 단계에서는 그 뒤 평가기를 호출한다. 생성된 계획에는 `planned_only`와 `performance_experiment_executed=false`가 명시된다. 계획의 명령은 실행하지 않았다.

코드 작성과 별도로 기존 실험 중복 및 계획/구현 일치 여부를 검토했다. 이 과정에서 발견한 누락·중복 측정 행, 부분 평균, 장면 전체 특징 결측, 실행 환경/결과 변조 검증 문제를 수정했다. 수정 후 위 자동 검사를 다시 실행했다.

현재 전달 가능한 결과는 **검증된 실험 구현과 실행 절차**다. 실제 성능 판단은 원본 입력 복구, D 수치 재현, 개발 잠금, 평가 실행을 완료한 뒤에만 가능하다.
