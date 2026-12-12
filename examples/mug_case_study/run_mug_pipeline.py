"""End-to-End 3D Vision Mini-Project: Mug Case Study (CPU-fast, NumPy).

Demonstrates the complete pipeline described in the book:
  1. Multi-view camera pose generation (c2w / w2c) & OpenCV coordinate check
  2. Analytical ray-casting to render synthetic multi-view RGB + depth maps
  3. Depth-to-3D point cloud backprojection & multi-view fusion
  4. Lightweight volumetric/SDF radius optimization via gradient descent
  5. Quantitative PSNR (2D image) and Chamfer Distance (3D geometry) evaluation
"""

from pathlib import Path
import numpy as np


def look_at_c2w(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Build OpenCV-style camera-to-world [4, 4] (+Z forward, +Y down, +X right)."""
    forward = target - cam_pos
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c2w = np.eye(4, dtype=float)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = forward
    c2w[:3, 3] = cam_pos
    assert np.isclose(np.linalg.det(c2w[:3, :3]), 1.0, atol=1e-6)
    return c2w


def render_sphere_rgbd(c2w: np.ndarray, K: np.ndarray, H: int, W: int, radius: float):
    """Analytically render RGB + Depth of a unit-centered mug/sphere proxy."""
    yy, xx = np.mgrid[0:H, 0:W]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    dirs_cam = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)], axis=-1)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
    dirs_w = dirs_cam @ c2w[:3, :3].T
    orig = np.broadcast_to(c2w[:3, 3], dirs_w.shape)

    b = np.sum(orig * dirs_w, axis=-1)
    c = np.sum(orig * orig, axis=-1) - radius * radius
    disc = b * b - c
    hit = disc > 0.0
    t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0.0)), 0.0)
    pts = orig + dirs_w * t[..., None]
    normals = pts / (np.linalg.norm(pts, axis=-1, keepdims=True) + 1e-8)

    light = np.array([0.4, 0.7, 0.6]); light /= np.linalg.norm(light)
    shade = np.clip(np.sum(normals * light, axis=-1), 0.0, 1.0)
    albedo = np.array([0.82, 0.42, 0.30])
    rgb = np.where(hit[..., None], albedo * (0.15 + 0.85 * shade[..., None]), 0.1)
    depth = np.where(hit, t * dirs_cam[..., 2], 0.0)
    return rgb, depth, hit


def backproject_depth(depth: np.ndarray, hit: np.ndarray, c2w: np.ndarray, K: np.ndarray):
    """Backproject valid depth pixels to world-space 3D point cloud."""
    H, W = depth.shape
    yy, xx = np.mgrid[0:H, 0:W]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    z = depth[hit]
    x = (xx[hit] - cx) * z / fx
    y = (yy[hit] - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=-1)
    return pts_cam @ c2w[:3, :3].T + c2w[:3, 3]


def chamfer_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Symmetric squared Chamfer Distance between two point clouds."""
    d2 = np.sum((p[:, None, :] - q[None, :, :]) ** 2, axis=-1)
    return float(np.mean(np.min(d2, axis=1)) + np.mean(np.min(d2, axis=0)))


def main():
    H, W = 48, 48
    K = np.array([[48.0, 0.0, W / 2.0], [0.0, 48.0, H / 2.0], [0.0, 0.0, 1.0]])
    true_r = 0.65

    # 1-2. Multi-view cameras & RGB-D rendering
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    views = []
    fused_pts = []
    for ang in angles:
        cam_pos = np.array([2.4 * np.cos(ang), 0.6, 2.4 * np.sin(ang)])
        c2w = look_at_c2w(cam_pos, np.zeros(3))
        rgb, depth, hit = render_sphere_rgbd(c2w, K, H, W, true_r)
        views.append((c2w, rgb, depth, hit))
        fused_pts.append(backproject_depth(depth, hit, c2w, K))

    # 3. Fused 3D point cloud from backprojected multi-view depths
    pc_fused = np.vstack(fused_pts)
    rng = np.random.default_rng(0)
    idx_sub = rng.choice(len(pc_fused), size=min(400, len(pc_fused)), replace=False)
    pc_gt = pc_fused[idx_sub]

    # 4. Optimize implicit SDF radius r_hat from initial guess r=0.40 via silhouette/RGB loss
    r_hat = 0.40
    lr = 0.35
    eps = 1e-3
    for _ in range(25):
        loss_p = loss_m = 0.0
        for c2w, rgb_gt, _, _ in views:
            rgb_p, _, _ = render_sphere_rgbd(c2w, K, H, W, r_hat + eps)
            rgb_m, _, _ = render_sphere_rgbd(c2w, K, H, W, r_hat - eps)
            loss_p += float(np.mean((rgb_p - rgb_gt) ** 2))
            loss_m += float(np.mean((rgb_m - rgb_gt) ** 2))
        grad = (loss_p - loss_m) / (2.0 * eps * len(views))
        r_hat -= lr * grad

    # 5. Evaluate final 2D PSNR and 3D Chamfer Distance
    mses = []
    pred_pts = []
    for c2w, rgb_gt, _, _ in views:
        rgb_pred, dep_pred, hit_pred = render_sphere_rgbd(c2w, K, H, W, r_hat)
        mses.append(float(np.mean((rgb_pred - rgb_gt) ** 2)))
        pred_pts.append(backproject_depth(dep_pred, hit_pred, c2w, K))
    pc_pred = np.vstack(pred_pts)
    pc_pred = pc_pred[rng.choice(len(pc_pred), size=min(400, len(pc_pred)), replace=False)]

    psnr = -10.0 * np.log10(max(float(np.mean(mses)), 1e-10))
    cd = chamfer_distance(pc_pred, pc_gt)
    print(f"Fused multi-view point cloud: {pc_fused.shape}")
    print(f"Optimized radius r_hat = {r_hat:.4f} (true = {true_r:.4f})")
    print(f"Final 2D PSNR = {psnr:.2f} dB | 3D Chamfer Distance = {cd:.6f}")


if __name__ == "__main__":
    main()
