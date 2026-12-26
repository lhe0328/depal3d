"""점군에서 박스 윗면을 찾아 집기 자세를 계산한다."""
import numpy as np
import open3d as o3d


def transform(points, T):
    return (T[:3, :3] @ points.T).T + T[:3, 3]


def remove_floor(pcd, dist=0.01):
    """RANSAC으로 가장 큰 평면(바닥)을 찾아 제거하고 평면식을 돌려준다."""
    plane, inliers = pcd.segment_plane(distance_threshold=dist, ransac_n=3, num_iterations=1000)
    return pcd.select_by_index(inliers, invert=True), np.array(plane)


def find_box_tops(points_base, min_height=0.18, eps=0.012, min_points=200):
    """로봇 기준 좌표(z 위) 점군에서 박스 윗면 후보를 클러스터로 나눈다.
    1) 위를 향한 법선만 남김  2) 팔레트 윗면 높이 이하 제거  3) DBSCAN"""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points_base))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.04, max_nn=100))
    pcd.orient_normals_to_align_with_direction((0, 0, 1))
    n = np.asarray(pcd.normals)
    p = np.asarray(pcd.points)
    keep = (n[:, 2] > 0.95) & (p[:, 2] > min_height)
    top = pcd.select_by_index(np.where(keep)[0])
    labels = np.array(top.cluster_dbscan(eps=eps, min_points=10))
    tops = []
    for lab in range(labels.max() + 1 if labels.size else 0):
        idx = np.where(labels == lab)[0]
        if len(idx) < min_points:
            continue
        tops.append(np.asarray(top.points)[idx])
    return tops


def grasp_pose(top_points):
    """윗면 점들 → 중심, 방향(yaw), 크기. 2D PCA로 긴 변 방향을 구한다."""
    c = top_points.mean(axis=0)
    xy = top_points[:, :2] - c[:2]
    w, v = np.linalg.eigh(np.cov(xy.T))
    major = v[:, np.argmax(w)]
    yaw = np.arctan2(major[1], major[0])
    R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    local = xy @ R.T
    ext = local.max(axis=0) - local.min(axis=0)
    # 윗면 중심은 경계 기준으로 다시 잡는다 (점 밀도 치우침 보정)
    mid = (local.max(axis=0) + local.min(axis=0)) / 2
    c_xy = c[:2] + R.T @ mid
    return dict(center=[float(c_xy[0]), float(c_xy[1]), float(c[2])],
                yaw_deg=float(np.rad2deg(yaw)), size_xy=[float(ext[0]), float(ext[1])],
                n_points=int(len(top_points)))
