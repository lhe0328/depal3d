"""검출 결과와 정답 비교: 위치 오차[mm], 방향 오차[deg]."""
import numpy as np


def yaw_err(a, b):
    """직사각형 윗면은 90° 대칭이라 90° 주기로 비교"""
    d = (a - b + 45) % 90 - 45
    return abs(d)


def match(dets, gts, max_dist=0.10):
    rows, used = [], set()
    for g in gts:
        best, bd = None, max_dist
        for i, d in enumerate(dets):
            if i in used:
                continue
            dist = np.linalg.norm(np.array(d["center"]) - np.array(g["top_center_base"]))
            if dist < bd:
                best, bd = i, dist
        if best is None:
            rows.append(dict(gt=g["id"], found=False))
            continue
        used.add(best)
        d = dets[best]
        e = np.array(d["center"]) - np.array(g["top_center_base"])
        rows.append(dict(gt=g["id"], found=True, det=best,
                         pos_mm=float(np.linalg.norm(e) * 1000), xy_mm=float(np.linalg.norm(e[:2]) * 1000),
                         z_mm=float(abs(e[2]) * 1000), yaw_deg=float(yaw_err(d["yaw_deg"], g["yaw_base_deg"]))))
    extra = [i for i in range(len(dets)) if i not in used]
    return rows, extra
