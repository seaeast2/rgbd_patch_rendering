# 실험 5~7 · 촬영본 경계와 밝기 보정

**실사진에서 거리 방식의 오차 증가를 잦은 촬영본 전환으로 설명하기 어려웠다.** 다섯 장소를 같은 비중으로 평가하면 거리 방식은 출처 경계 비율이 0.1413%p 낮았고 공통 영역 RGB MAE가 0.2793 높았다. 양쪽 모두 경계가 없는 픽셀의 기여는 +0.1745, 거리 방식에만 경계가 있는 픽셀의 기여는 +0.0123이었다. 기존 13장을 다시 쓴 탐색 분석이다.

| 비교 | camera_parent MAE | distance MAE | 거리 − 부모 |
|---|---:|---:|---:|
| 점 | 17.5020 | 17.7813 | +0.2793 |
| 점, 입력 밝기 보정 | 18.7909 | 18.8699 | +0.0790 |
| 고정 가우시안 | 18.1902 | 18.7134 | +0.5232 |

점 방식에서 밝기 보정은 거리 방식의 경계 오차 S를 0.3594 낮췄다. 그러나 MAE가 13장 중 10장에서 증가했다. 두 방식의 격차가 줄어든 이유는 부모 방식의 오차가 더 크게 증가했기 때문이다.

- [계획서](../seam_study.md) · [실행 코드](../run_seams.py) · [단위 검사](../test_seams.py)
- [실험 5 보고서](synthetic/RESULTS.md) · [합성 310조건](synthetic/synthetic.csv)
- [실험 6~7 보고서와 대표 화면 6장](real/RESULTS.md) · [시점별 지표](real/per_target.csv) · [집계와 장소 제외 분석](real/summary.csv)
- [경계 쌍](real/edge_groups.csv) · [픽셀 기여도](real/pixel_groups.csv) · [보정 계수](real/gains.csv) · [보정 전후 차이](real/correction.csv)
- [기존 13장 재현 오차](real/reproduction.csv) · [실행 환경과 입력 식별자](real/run.json) · [독립 검산 및 ZIP 해시](audit.log)

## 재현 범위

저장소 루트에서 계획서 순서로 실행한다. Python 3.11.18, NumPy 1.26.4, SciPy 1.11.2, Pillow 13.0.0을 사용했다. 실사진은 기존 VP0·VP1 결과가 필요하다. 이전 pairs.csv가 있는 실행에서 피복률과 MAE 원값을 대조했다. 평가 입력, 모델 환경, 전체 출력 ZIP은 로컬에 보관했다.

기준 커밋은 c052398443ac05f22cac4cb1a495ba0d15331bd7이다. 실행 당시 추가한 코드의 해시는 각 run.json에 있다. 각 verification.json은 원래 ZIP 안의 파일을 기준으로 하며 아래 목록은 저장소에 포함된 자료만 검증한다.

```bash
cd docs/observation_selection_20261213/seam-20261214-001
sha256sum -c SHA256SUMS
```
