"""핀홀 카메라: 깊이 렌더링(레이캐스팅)과 깊이 → 3D 점 역투영."""
import numpy as np
import open3d as o3d

# 640x480 핀홀 카메라 (Kinect급 값)
W, H = 640, 480
K = np.array([[525.0, 0, 319.5], [0, 525.0, 239.5], [0, 0, 1]])


def look_at(eye, target, up=(0, 1, 0)):
    """카메라 → 월드 변환 T_world_cam. 카메라 좌표: x 오른쪽, y 아래, z 앞(광축)."""
    eye, target, up = map(np.asarray, (eye, target, up))
    z = target - eye; z = z / np.linalg.norm(z)
    x = np.cross(z, up); x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def render_depth(meshes, T_world_cam, noise=0.0, dropout=0.0, seed=0):
    """레이캐스팅으로 깊이 영상[m]을 만든다. 맞지 않은 픽셀은 0.
    noise: 깊이에 비례하는 가우시안 노이즈 계수, dropout: 무작위로 비우는 픽셀 비율"""
    scene = o3d.t.geometry.RaycastingScene()
    for m in meshes:
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    T_cam_world = np.linalg.inv(T_world_cam)
    rays = scene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(T_cam_world), W, H)
    ans = scene.cast_rays(rays)
    t = ans["t_hit"].numpy()
    r = rays.numpy()
    pts_world = r[..., :3] + r[..., 3:] * t[..., None]
    pts_cam = (T_cam_world[:3, :3] @ pts_world.reshape(-1, 3).T).T + T_cam_world[:3, 3]
    depth = pts_cam[:, 2].reshape(H, W)
    depth[~np.isfinite(t)] = 0.0
    rng = np.random.default_rng(seed)
    if noise > 0:
        valid = depth > 0
        depth[valid] += rng.normal(0, noise * depth[valid] ** 2)
    if dropout > 0:
        depth[rng.random(depth.shape) < dropout] = 0.0
    return depth.astype(np.float32)


def backproject(depth, K=K):
    """깊이 영상 → 카메라 좌표 점군. 핀홀 모델 역투영:
    X = (u - cx) * Z / fx,  Y = (v - cy) * Z / fy,  Z = depth(u, v)"""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    v, u = np.indices(depth.shape)
    Z = depth
    valid = Z > 0
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    return np.stack([X[valid], Y[valid], Z[valid]], axis=1)


def project(points_cam, K=K):
    """카메라 좌표 3D 점 → 픽셀 (검증용 정투영)"""
    p = (K @ points_cam.T).T
    return p[:, :2] / p[:, 2:3]
