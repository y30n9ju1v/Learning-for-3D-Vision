"""End-to-End 3D Vision Mini-Project: Mug Case Study (CPU-fast, NumPy-only).

Why a sphere proxy?
  Before scaling to full multi-view mug meshes or NeRF/3DGS on GPU, this script
  verifies the entire 3D vision pipeline analytically on CPU using a 1-parameter
  unit-centered sphere proxy (radius r) so every stage runs in <1 second with
  zero external datasets or PyTorch3D dependencies:

  1. Multi-view camera pose generation (c2w / w2c) & OpenCV coordinate check
  2. Analytical ray-casting to render synthetic multi-view RGB + depth maps
  3. Depth-to-3D point cloud backprojection & multi-view fusion
  4. Smooth SDF alpha-mask radius optimization via gradient descent
  5. Quantitative PSNR (2D image) and Chamfer Distance (3D geometry) evaluation
"""

import numpy as np


def look_at_c2w(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Build OpenCV-style camera-to-world [4, 4] (+Z forward, +Y down, +X right)."""
    forward = target - cam_pos
    fwd_norm = float(np.linalg.norm(forward))
    if fwd_norm < 1e-8:
        raise ValueError("cam_pos and target must not coincide.")
    forward = forward / fwd_norm

    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, world_up)
    if float(np.linalg.norm(right)) < 1e-6:
        # Fallback up vector when camera looks straight along +/-Y
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)

    down = np.cross(forward, right)
    c2w = np.eye(4, dtype=float)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = forward
    c2w[:3, 3] = cam_pos
    assert np.isclose(np.linalg.det(c2w[:3, :3]), 1.0, atol=1e-6)
    return c2w


def _cast_rays(c2w: np.ndarray, K: np.ndarray, H: int, W: int):
    yy, xx = np.mgrid[0:H, 0:W]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    dirs_cam = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)], axis=-1)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
    dirs_w = dirs_cam @ c2w[:3, :3].T
    orig = np.broadcast_to(c2w[:3, 3], dirs_w.shape)
    return orig, dirs_w, dirs_cam


def render_sphere_soft_alpha(
    c2w: np.ndarray, K: np.ndarray, H: int, W: int, radius: float, tau: float = 0.04
) -> np.ndarray:
    """Differentiable smooth SDF silhouette alpha mask: sigmoid(-sdf / tau)."""
    orig, dirs_w, _ = _cast_rays(c2w, K, H, W)
    b = np.sum(orig * dirs_w, axis=-1)
    # Closest point on forward ray to origin gives ray-to-sphere signed distance
    t_closest = np.maximum(-b, 0.0)
    closest_pts = orig + dirs_w * t_closest[..., None]
    ray_dist = np.linalg.norm(closest_pts, axis=-1)
    sdf = ray_dist - radius
    z = np.clip(-sdf / tau, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def render_sphere_rgbd(c2w: np.ndarray, K: np.ndarray, H: int, W: int, radius: float):
    """Analytically render RGB + Depth of a unit-centered mug/sphere proxy."""
    orig, dirs_w, dirs_cam = _cast_rays(c2w, K, H, W)

    b = np.sum(orig * dirs_w, axis=-1)
    c = np.sum(orig * orig, axis=-1) - radius * radius
    disc = b * b - c
    hit = disc > 0.0
    t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0.0)), 0.0)
    pts = orig + dirs_w * t[..., None]
    normals = pts / (np.linalg.norm(pts, axis=-1, keepdims=True) + 1e-8)

    light = np.array([0.4, 0.7, 0.6])
    light /= np.linalg.norm(light)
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
    if z.size == 0:
        return np.zeros((0, 3), dtype=float)
    x = (xx[hit] - cx) * z / fx
    y = (yy[hit] - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=-1)
    return pts_cam @ c2w[:3, :3].T + c2w[:3, 3]


def chamfer_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Symmetric squared Chamfer Distance between two point clouds."""
    if len(p) == 0 or len(q) == 0:
        raise ValueError("Cannot compute Chamfer Distance on an empty point cloud.")
    d2 = np.sum((p[:, None, :] - q[None, :, :]) ** 2, axis=-1)
    return float(np.mean(np.min(d2, axis=1)) + np.mean(np.min(d2, axis=0)))


def main():
    H, W = 48, 48
    K = np.array([[48.0, 0.0, W / 2.0], [0.0, 48.0, H / 2.0], [0.0, 0.0, 1.0]])
    true_r = 0.65
    tau = 0.04

    # 1-2. Multi-view cameras & RGB-D + smooth silhouette rendering
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    views = []
    fused_pts = []
    for ang in angles:
        cam_pos = np.array([2.4 * np.cos(ang), 0.6, 2.4 * np.sin(ang)])
        c2w = look_at_c2w(cam_pos, np.zeros(3))
        rgb, depth, hit = render_sphere_rgbd(c2w, K, H, W, true_r)
        alpha_gt = render_sphere_soft_alpha(c2w, K, H, W, true_r, tau=tau)
        views.append((c2w, rgb, depth, hit, alpha_gt))
        pts = backproject_depth(depth, hit, c2w, K)
        if len(pts) > 0:
            fused_pts.append(pts)

    # 3. Fused 3D point cloud from backprojected multi-view depths
    pc_fused = np.vstack(fused_pts) if fused_pts else np.zeros((0, 3), dtype=float)
    if len(pc_fused) == 0:
        raise RuntimeError("No valid ground-truth surface points were backprojected.")
    rng = np.random.default_rng(0)
    idx_sub = rng.choice(len(pc_fused), size=min(400, len(pc_fused)), replace=False)
    pc_gt = pc_fused[idx_sub]

    # 4. Optimize implicit SDF radius r_hat from initial guess r=0.40 via smooth SDF alpha mask
    r_hat = 0.40
    lr = 0.20
    eps = 1e-3
    for _ in range(40):
        loss_p = loss_m = 0.0
        for c2w, _, _, _, alpha_gt in views:
            a_p = render_sphere_soft_alpha(c2w, K, H, W, r_hat + eps, tau=tau)
            a_m = render_sphere_soft_alpha(c2w, K, H, W, r_hat - eps, tau=tau)
            loss_p += float(np.mean((a_p - alpha_gt) ** 2))
            loss_m += float(np.mean((a_m - alpha_gt) ** 2))
        grad = (loss_p - loss_m) / (2.0 * eps * len(views))
        r_hat = max(0.05, r_hat - lr * grad)

    # 5. Evaluate final 2D PSNR and 3D Chamfer Distance
    mses = []
    pred_pts = []
    for c2w, rgb_gt, _, _, _ in views:
        rgb_pred, dep_pred, hit_pred = render_sphere_rgbd(c2w, K, H, W, r_hat)
        mses.append(float(np.mean((rgb_pred - rgb_gt) ** 2)))
        pts = backproject_depth(dep_pred, hit_pred, c2w, K)
        if len(pts) > 0:
            pred_pts.append(pts)

    pc_pred = np.vstack(pred_pts) if pred_pts else np.zeros((0, 3), dtype=float)
    if len(pc_pred) == 0:
        raise RuntimeError(f"Predicted point cloud is empty at r_hat={r_hat:.4f}.")
    pc_pred = pc_pred[rng.choice(len(pc_pred), size=min(400, len(pc_pred)), replace=False)]

    psnr = -10.0 * np.log10(max(float(np.mean(mses)), 1e-10))
    cd = chamfer_distance(pc_pred, pc_gt)
    print(f"Fused multi-view point cloud: {pc_fused.shape}")
    print(f"Optimized radius r_hat = {r_hat:.4f} (true = {true_r:.4f})")
    print(f"Final 2D PSNR = {psnr:.2f} dB | 3D Chamfer Distance = {cd:.6f}")


if __name__ == "__main__":
    main()
