"""가상 디팔레타이징 장면: 바닥 + 팔레트 + 2층 박스 더미, 박스별 정답 자세 저장."""
import json
import numpy as np
import open3d as o3d

PALLET = dict(size=(1.2, 1.0, 0.15))  # x, y, z [m]


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def make_box(size, center, yaw):
    """size=(sx,sy,sz), center=박스 중심(월드), yaw=z축 회전[rad]"""
    m = o3d.geometry.TriangleMesh.create_box(*size)
    m.translate(-np.array(size) / 2)          # 원점 중심으로
    m.rotate(rot_z(yaw), center=(0, 0, 0))
    m.translate(center)
    return m


def build_scene(seed=0, gap=(0.02, 0.04), cols=3, rows=2, top_ratio=0.5):
    """gap: 이웃 박스 사이 간격 범위[m]. 간격을 0에 가깝게 주면 붙은 박스 실패 사례를 만들 수 있음."""
    rng = np.random.default_rng(seed)
    meshes = []
    # 바닥
    floor = o3d.geometry.TriangleMesh.create_box(4, 4, 0.01)
    floor.translate((-2, -2, -0.01))
    meshes.append(floor)
    # 팔레트 (월드 원점 = 팔레트 바닥 중앙)
    px, py, pz = PALLET["size"]
    meshes.append(make_box(PALLET["size"], (0, 0, pz / 2), 0.0))

    boxes = []
    cell_x, cell_y = px / cols, py / rows
    z0 = pz
    # 1층: 격자 전부, 2층: 일부 위치에만 같은 자리로 쌓기
    top_cells = set(rng.choice(cols * rows, size=int(cols * rows * top_ratio), replace=False).tolist())
    for layer in (0, 1):
        for i in range(cols):
            for j in range(rows):
                k = i * rows + j
                if layer == 1 and k not in top_cells:
                    continue
                g = rng.uniform(*gap)
                sx = cell_x - g
                sy = cell_y - rng.uniform(*gap)
                sz = rng.uniform(0.20, 0.28) if layer == 0 else rng.uniform(0.18, 0.26)
                cx = -px / 2 + cell_x * (i + 0.5) + rng.uniform(-0.005, 0.005)
                cy = -py / 2 + cell_y * (j + 0.5) + rng.uniform(-0.005, 0.005)
                yaw = np.deg2rad(rng.uniform(-4, 4))
                base_z = z0 if layer == 0 else z0 + boxes[[b["cell"] for b in boxes].index(k)]["size"][2]
                center = (cx, cy, base_z + sz / 2)
                meshes.append(make_box((sx, sy, sz), center, yaw))
                boxes.append(dict(id=len(boxes), layer=layer, cell=k, size=[sx, sy, sz],
                                  center=list(center), yaw_deg=float(np.rad2deg(yaw))))
    # 집을 수 있는 박스 = 위에 다른 박스가 없는 박스
    covered = {b["cell"] for b in boxes if b["layer"] == 1}
    for b in boxes:
        b["pickable"] = b["layer"] == 1 or b["cell"] not in covered
        b["top_center"] = [b["center"][0], b["center"][1], b["center"][2] + b["size"][2] / 2]
    return meshes, boxes


def save_gt(boxes, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(boxes, f, ensure_ascii=False, indent=2)
