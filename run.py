"""디팔레타이징 인식 파이프라인 전체 실행.

깊이 영상 → 역투영(카메라 좌표 점군) → 바닥 제거(RANSAC) → 로봇 기준 좌표 변환
→ 박스 윗면 분리(법선 + DBSCAN) → 집기 자세 → 정답과 오차 비교
"""
import argparse
import json
import os
import numpy as np
import open3d as o3d

from depal3d.scene import build_scene, save_gt
from depal3d.camera import look_at, render_depth, backproject, project, K
from depal3d.detect import transform, remove_floor, find_box_tops, grasp_pose
from depal3d.evaluate import match


def pose(x, y, z, yaw_deg):
    T = np.eye(4)
    c, s = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = (x, y, z)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.0, help="깊이 노이즈 계수 (예: 0.002)")
    ap.add_argument("--dropout", type=float, default=0.0, help="빈 픽셀 비율 (예: 0.02)")
    ap.add_argument("--gap", type=float, nargs=2, default=(0.02, 0.04), help="박스 간격 범위[m]")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # 1) 장면과 정답
    meshes, boxes = build_scene(seed=a.seed, gap=tuple(a.gap))

    # 2) 좌표계: 월드(팔레트 바닥 중앙) / 로봇 베이스 / 카메라
    T_world_base = pose(-1.0, 0.0, 0.0, 0.0)          # 로봇은 팔레트 옆 1 m
    T_world_cam = look_at(eye=(0.2, -0.3, 2.6), target=(0.0, 0.0, 0.3))
    T_base_world = np.linalg.inv(T_world_base)
    T_base_cam = T_base_world @ T_world_cam            # 카메라 → 로봇 (hand-eye 결과에 해당, 여기선 알고 있다고 가정)

    gts = []
    for b in boxes:
        b["top_center_base"] = transform(np.array([b["top_center"]]), T_base_world)[0].tolist()
        b["yaw_base_deg"] = b["yaw_deg"] - 0.0
        if b["pickable"]:
            gts.append(b)
    save_gt(boxes, os.path.join(a.out, "gt.json"))

    # 3) 깊이 영상
    depth = render_depth(meshes, T_world_cam, noise=a.noise, dropout=a.dropout, seed=a.seed)
    np.save(os.path.join(a.out, "depth.npy"), depth)

    # 4) 역투영 + 재투영으로 검증
    pts_cam = backproject(depth)
    v, u = np.nonzero(depth > 0)
    reproj = np.abs(project(pts_cam) - np.stack([u, v], 1)).max()

    # 5) 바닥 제거 (카메라 좌표에서 RANSAC)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_cam))
    pcd = pcd.voxel_down_sample(0.004)
    pcd, floor = remove_floor(pcd)

    # 6) 로봇 기준 좌표로 변환 → 윗면 분리 → 집기 자세
    pts_base = transform(np.asarray(pcd.points), T_base_cam)
    tops = find_box_tops(pts_base)
    dets = [grasp_pose(t) for t in tops]

    # 7) 평가
    rows, extra = match(dets, gts)
    found = [r for r in rows if r["found"]]
    lines = [f"# 결과 (seed={a.seed}, noise={a.noise}, dropout={a.dropout}, gap={a.gap})", "",
             f"- 재투영 최대 오차: {reproj:.2e} px",
             f"- 바닥 평면 (카메라 좌표): {np.round(floor, 4).tolist()}",
             f"- 집을 수 있는 박스: {len(gts)}개 / 검출: {len(dets)}개 / 매칭: {len(found)}개 / 정답 없는 검출: {len(extra)}개", "",
             "| 정답 id | 검출 | 위치 오차 [mm] | 수평 [mm] | 높이 [mm] | 방향 오차 [°] |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        if r["found"]:
            lines.append(f"| {r['gt']} | O | {r['pos_mm']:.1f} | {r['xy_mm']:.1f} | {r['z_mm']:.1f} | {r['yaw_deg']:.2f} |")
        else:
            lines.append(f"| {r['gt']} | X | - | - | - | - |")
    if found:
        lines += ["", f"- 평균 위치 오차 {np.mean([r['pos_mm'] for r in found]):.1f} mm, "
                      f"최대 {np.max([r['pos_mm'] for r in found]):.1f} mm, "
                      f"평균 방향 오차 {np.mean([r['yaw_deg'] for r in found]):.2f}°"]
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(os.path.join(a.out, "detections_base.json"), "w", encoding="utf-8") as f:
        json.dump(dets, f, ensure_ascii=False, indent=2)

    # 8) 위에서 본 그림
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        ax[0].imshow(depth, cmap="viridis"); ax[0].set_title("depth [m]"); ax[0].axis("off")
        for i, t in enumerate(tops):
            ax[1].scatter(t[:, 0], t[:, 1], s=1)
            d = dets[i]; ax[1].text(d["center"][0], d["center"][1], str(i), fontsize=9)
        for g in gts:
            ax[1].plot(g["top_center_base"][0], g["top_center_base"][1], "k+", ms=10)
        ax[1].set_aspect("equal"); ax[1].set_title("box tops in robot base frame (+ = ground truth)")
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "result.png"), dpi=120)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
