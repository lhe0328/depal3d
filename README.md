# depal3d — 박스 디팔레타이징 3D 인식 미니 파이프라인

팔레트 위 박스 더미의 깊이 영상에서 박스마다 집을 위치와 방향을 계산하고, 정답과 비교해 오차를 잰다.

```
깊이 영상 → 역투영(카메라 좌표 점군) → 바닥 제거(RANSAC)
→ 카메라 → 로봇 기준 좌표 변환 → 박스 윗면 분리(법선 + DBSCAN)
→ 집기 자세(중심·방향) → 정답 대비 위치[mm]·방향[°] 오차
```

## 실행 (Windows / Ubuntu 공통)

Python 3.11 권장 (Open3D가 지원하는 버전).

```bash
# Windows (PowerShell)
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run.py

# Ubuntu
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

GPU는 쓰지 않는다. 깊이 영상은 Open3D 레이캐스팅(CPU)으로 만든다.

## 옵션

| 옵션 | 의미 | 예 |
|---|---|---|
| `--seed` | 장면 난수 | `--seed 3` |
| `--noise` | 깊이 노이즈 계수 (표준편차 = 계수 × 깊이²) | `--noise 0.001` |
| `--dropout` | 비는 픽셀 비율 | `--dropout 0.02` |
| `--gap` | 이웃 박스 간격 범위 [m] | `--gap 0.0 0.006` (붙은 박스) |
| `--out` | 결과 폴더 | `--out outputs/noisy` |

결과 폴더: `report.md`(오차 표), `result.png`(깊이 영상 + 윗면 분리 결과), `detections_base.json`, `gt.json`, `depth.npy`

## 구조

| 파일 | 내용 |
|---|---|
| `depal3d/scene.py` | 바닥·팔레트·2층 박스 장면 생성, 박스별 정답 자세 |
| `depal3d/camera.py` | 핀홀 카메라, 깊이 렌더링, 역투영(직접 구현), 투영 |
| `depal3d/detect.py` | RANSAC 바닥 제거, 윗면 분리, PCA 기반 집기 자세 |
| `depal3d/evaluate.py` | 정답 매칭, 위치·방향 오차 |
| `run.py` | 전체 실행 |

## 좌표계

- 월드: 팔레트 바닥 중앙, z 위
- 로봇 베이스: 팔레트 옆 1 m (`T_world_base`)
- 카메라: x 오른쪽, y 아래, z 광축 (`T_world_cam`)
- `T_base_cam = T_base_world @ T_world_cam` — 실제 현장에서는 hand-eye 캘리브레이션으로 구하는 값. 여기서는 알고 있다고 가정

## 결과 기록 (직접 돌린 값으로 채우기)

| 조건 | 집을 수 있는 박스 | 매칭 | 평균 위치 오차 | 최대 | 평균 방향 오차 |
|---|---|---|---|---|---|
| 노이즈 없음 |  |  |  |  |  |
| noise 0.001 + dropout 0.02 |  |  |  |  |  |
| noise 0.002 + dropout 0.02 |  |  |  |  |  |
| 붙은 박스 (gap 0–6 mm) |  |  |  |  |  |

## 실패 분석 (직접 채우기)

- 어떤 조건에서 검출이 무너지는가
- 원인은 무엇인가 (법선 추정, DBSCAN 간격, 가려짐 …)
- 무엇을 바꿨고 결과가 어떻게 달라졌는가
