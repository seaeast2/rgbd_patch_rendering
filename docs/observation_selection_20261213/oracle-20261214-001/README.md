# 실험 8 · 분할셀마다 촬영본을 고르면 얼마나 더 좋아질 수 있는가?

[계획서](../oracle_study.md) · [8A 합성 검산](synthetic/RESULTS.md) · [8B·8C 전체 보고서와 대표 화면](real/RESULTS.md) · [집계 CSV](real/summary.csv) · [독립 검증](audit.json)

**부모 패치의 우선 촬영본을 정답으로 골라도 분할셀마다 따로 고를 때 추가 이득이 남았다.** 다만 거리 방식 자체의 개선 여지에 비해 그 폭은 작았다. 고정 영역에서 셀별 거리 선택을 정답 기반 선택으로 바꾸면 MAE가 2.83765 줄었다. 부모도 정답을 보고 선택할 수 있게 한 뒤 비교하면 셀별 선택의 추가 이득은 0.43352였다.

평가는 ETH3D 13개 시점을 장소 안에서 먼저 평균하고 5개 장소에 같은 가중치를 줬다. P+는 부모가 비운 셀에 후보가 있을 때만 거리 방식으로 채운다. D는 각 셀에서 거리로 고른다. 두 오라클은 같은 후보를 정답 사진과 대조해 각각 부모와 분할셀 단위로 고른다.

| 실험 | 비교 | 관찰 |
|---|---|---|
| 8A 합성 | 좌우의 최선 촬영본이 다른 벽 | 부모 오라클 MAE 16, 셀 오라클 0. 좌우를 한 셀로 합치면 둘 다 16 |
| 8B 고정 소유 영역 M | P+-Oracle → D-Oracle | 5개 장소 모두 개선. 초원 0.11114부터 사무실 0.74893까지 |
| 8C 전체 렌더링, λ=64 | P+-Oracle → D-Oracle | 구멍 비용을 포함한 L은 20.34844에서 19.32036으로 감소. 피복률은 75.81505%에서 76.47292%로 상승 |

**8B의 정확한 최저 오차는 화면의 35.84029%에 해당하는 M에서만 성립한다.** 그중 유효 후보가 둘 이상인 셀의 픽셀을 모은 M2는 전체 화면의 21.07778%다. 복도를 제외해도 추가 MAE 감소는 0.41058이었다.

**8C에서 두 오라클이 모두 그린 영역의 MAE는 13장 모두 줄었다.** 평균 감소량은 0.58606이다. 피복률은 12장에서 올랐지만 배관실 0634에서 0.29701%p 내렸다. 구멍 비용 λ를 32와 128로 바꿔도 두 지표의 평균 개선 방향이 유지됐다. λ=32의 피복률 변화는 +0.04091%p에 그쳤다.

D-Oracle은 부모의 해에서도 출발하므로 L이 더 커지지 않는다. 이 초기화를 제외해도 주 조건의 평균 L 감소는 1.02410이었다. 8C는 전역 최적을 보장하지 않는다. 아래 그래프의 여섯 방식 공통 영역에서는 기존 D의 MAE가 17.67915로 P+의 17.40681보다 컸다. 정답 없이 이득을 얻을 수 있는지는 별도 영상으로 검증해야 한다.

![장소별 고정 영역의 개선 폭](real/fixed_gains.png)

![구멍 비용 64에서 여섯 방식의 화면 피복률과 여섯 방식 공통 영역 MAE](real/lambda_64.png)

[합성 비교](synthetic/wall.png) · [사무실 0250 부모 안의 촬영본 선택](real/office/0250/parent_example.png) · [배관실 0645 전체 화면](real/pipes/0645/full.png) · [M과 M2 면적](real/area.png) · [λ=32](real/lambda_32.png) · [λ=128](real/lambda_128.png)

## 검증과 재현

- [단위 검사 4건](real/tests.log)과 [합성 13건](synthetic/synthetic.csv)을 통과했다. 합성에서 전체 재렌더링과 1,020회 비교했고 전수 탐색과의 최대 비용 차이는 0이었다.
- [기존 13장 재현](real/reproduction.csv)의 최대 차이는 7.11×10⁻¹⁵였다. [본 실행 검사](real/verification.json) 후 [별도 검증 코드](../audit_oracle.py)로 원래 후보 점에서 시점별 마스크와 승자 지도 286개를 다시 계산하고, 고정 영역 156행과 전체 렌더링 비용 234건을 확인했다.
- [실행 기록](real/run.json)의 커밋은 계획서를 받은 시점의 기준 커밋이다. 새 코드의 실제 실행본은 같은 파일의 SHA-256과 ZIP의 code 폴더에 기록했다. 독립 검증 코드는 본 실행 이후 추가했다.
- Drive의 `GradResearch/rgbd_patch_rendering/oracle-20261214-001`에 [합성 ZIP의 SHA-256](oracle_demo_20261214_150156_475801.zip.sha256) 및 [실영상 ZIP의 SHA-256](oracle_results_20261214_150157_797245.zip.sha256)과 해당 ZIP을 보관했다. 실영상 ZIP은 13장 전체의 PNG와 NPZ를 포함한다. 각 hashes.json은 ZIP 내부 파일용이고 [SHA256SUMS](SHA256SUMS)는 이 저장소 결과 폴더의 파일용이다.

저장소 루트에서 기존 VP0·VP1과 Python 환경을 사용한다. C++17 컴파일러가 필요하다. 아래 명령은 매번 새 폴더를 만든다.

```bash
set -e
D=docs/observation_selection_20261213
P=results/observation-selection-20261214-001/venv/bin/python
R=results/oracle-20261214-001
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" "$D/run_study.py" --check --scenes corridor office pipes meadow terrace
"$P" "$D/test_oracle.py"
"$P" "$D/run_oracle.py" --synthetic --out "$R/final"
"$P" "$D/run_oracle.py" --real --scenes corridor office --lambdas 64 --out "$R/run"
"$P" "$D/run_oracle.py" --real --scenes corridor office pipes meadow terrace --lambdas 64 32 128 --out "$R/final"
A=$(find "$R/final" -maxdepth 1 -type d -name 'oracle_results_*' | sort | tail -1)
"$P" "$D/audit_oracle.py" "$A"
```
