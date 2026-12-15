#!/usr/bin/env python3
"""
CMU 16-825 Ultralearning Lab Drills Verifier (Labs 1-5 + Fall 2026 Lab 4)
=========================================================================
이 스크립트는 실습 1~5(Assignment 1~5) 및 Fall 2026 Assignment 4(mini-LVSM / mini-VGGT)의
핵심 수학·텐서·기울기 불변량을 CPU 환경에서 수 초 내에 자동 검증합니다.

사용법:
    python examples/assignments/verify_all_drills.py              # 전체 실습 검증
    python examples/assignments/verify_all_drills.py --lab 3      # 특정 실습만 검증
    python examples/assignments/verify_all_drills.py --lab 4-f26  # Fall 2026 A4 검증
"""

import argparse
import math
import sys

VENV_GUIDE = (
    "가상환경 설치 안내:\n"
    "  python3 -m venv .venv && source .venv/bin/activate\n"
    "  pip install -r requirements.txt\n"
    "  (Python 3.12+ CPU 전용 환경이라면: pip install numpy torch)"
)

try:
    import numpy as np
except ImportError:
    print("[ERROR] NumPy가 설치되어 있지 않습니다. 아래 안내에 따라 가상환경을 활성화하십시오.")
    print(VENV_GUIDE)
    sys.exit(1)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _print_torch_skip(label: str) -> None:
    print(f"  -> SKIP ({label}): PyTorch 미설치로 건너뜀.")


def verify_lab1() -> tuple[int, int]:
    """Lab 1 (Assignment 1): Dolly Zoom, 정사면체·정육면체 외향 법선, 4종 상대 카메라 변환."""
    print("[Lab 1] PyTorch3D 렌더링 기초 드릴 검증...")

    # 1. Dolly Zoom: FOV가 5도 -> 120도 변할 때 투영 높이 일정 유지 검증
    h_obj = 1.0
    d0, fov0_deg = 3.0, 60.0
    half_width = d0 * math.tan(math.radians(fov0_deg) / 2.0)
    proj_heights = []
    for fov_deg in np.linspace(5.0, 120.0, 25):
        dist = half_width / math.tan(math.radians(fov_deg) / 2.0)
        proj_h = h_obj / (2.0 * dist * math.tan(math.radians(fov_deg) / 2.0))
        proj_heights.append(proj_h)
    assert np.var(proj_heights) < 1e-10, f"Dolly zoom projection height not constant: {np.var(proj_heights)}"

    def check_outward_normals(verts: np.ndarray, faces: np.ndarray, name: str) -> None:
        centroid = verts.mean(axis=0)
        for f in faces:
            v0, v1, v2 = verts[f[0]], verts[f[1]], verts[f[2]]
            normal = np.cross(v1 - v0, v2 - v0)
            face_center = (v0 + v1 + v2) / 3.0
            assert np.dot(normal, face_center - centroid) > 0, (
                f"Inward-facing triangle detected in {name}: {f}"
            )

    # 2a. 정사면체 외향 법선 검증
    tet_verts = np.array([
        [0.0, 1.0, 0.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [0.0, -1.0, -1.0],
    ], dtype=np.float64)
    tet_faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    check_outward_normals(tet_verts, tet_faces, "tetrahedron")

    # 2b. 정육면체(8정점, 12삼각형) 외향 법선 검증
    cube_verts = np.array([
        [-1.0, -1.0, -1.0],  # 0
        [ 1.0, -1.0, -1.0],  # 1
        [ 1.0,  1.0, -1.0],  # 2
        [-1.0,  1.0, -1.0],  # 3
        [-1.0, -1.0,  1.0],  # 4
        [ 1.0, -1.0,  1.0],  # 5
        [ 1.0,  1.0,  1.0],  # 6
        [-1.0,  1.0,  1.0],  # 7
    ], dtype=np.float64)
    cube_faces = np.array([
        [0, 2, 1], [0, 3, 2],  # -Z
        [4, 5, 6], [4, 6, 7],  # +Z
        [0, 1, 5], [0, 5, 4],  # -Y
        [2, 3, 7], [2, 7, 6],  # +Y
        [0, 4, 7], [0, 7, 3],  # -X
        [1, 2, 6], [1, 6, 5],  # +X
    ])
    check_outward_normals(cube_verts, cube_faces, "cube")

    # 3. 4종 상대 카메라 변환 (열벡터 vs PyTorch3D 행벡터 동치성 및 시점 이동 방향 검증)
    R0_col = np.eye(3)
    t0 = np.array([0.0, 0.0, 3.0])
    R0_row = R0_col.T
    X_probe = np.array([1.0, 0.0, 0.0])  # +X 방향 기준점

    views = [
        (
            "Z-axis -90deg roll",
            np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            np.array([0.0, 0.0, 0.0]),
            lambda origin_c, probe_c: np.allclose(origin_c, [0.0, 0.0, 3.0]) and probe_c[1] < -0.5,
        ),
        (
            "Zoom out (+Z)",
            np.eye(3),
            np.array([0.0, 0.0, 2.0]),
            lambda origin_c, probe_c: origin_c[2] > 4.9,
        ),
        (
            "Side shift (+X, -Y)",
            np.eye(3),
            np.array([0.5, -0.5, 0.0]),
            lambda origin_c, probe_c: origin_c[0] > 0.4 and origin_c[1] < -0.4,
        ),
        (
            "Orbit 90deg around origin",
            np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
            np.array([3.0, 0.0, 3.0]),
            lambda origin_c, probe_c: np.allclose(origin_c, [0.0, 0.0, 3.0]) and np.allclose(probe_c, [0.0, 0.0, 4.0]),
        ),
    ]

    origin_w = np.zeros(3)
    for name, R_rel_col, t_rel, check_fn in views:
        # 열벡터 합성
        origin_c_col = R_rel_col @ (R0_col @ origin_w + t0) + t_rel
        probe_c_col = R_rel_col @ (R0_col @ X_probe + t0) + t_rel
        # PyTorch3D 행벡터 합성: R_new = R0_row @ R_rel_col.T, t_new = R_rel_col @ t0 + t_rel
        R_new_row = R0_row @ R_rel_col.T
        t_new = R_rel_col @ t0 + t_rel
        origin_c_row = origin_w @ R_new_row + t_new
        probe_c_row = X_probe @ R_new_row + t_new
        assert np.allclose(origin_c_col, origin_c_row, atol=1e-6), f"Row/Col mismatch on {name}"
        assert np.allclose(probe_c_col, probe_c_row, atol=1e-6), f"Row/Col probe mismatch on {name}"
        assert check_fn(origin_c_col, probe_c_col), f"Camera direction check failed on {name}"

    print("  -> PASS: Dolly Zoom 불변량, 정사면체·정육면체 외향 법선, 4종 상대 카메라 변환 검증 완료.")
    return 1, 0


def verify_lab2() -> tuple[int, int]:
    """Lab 2 (Assignment 2): 단방향/양방향 Chamfer, F1@0.05, VoxelDecoder32 & PointCloudDecoder."""
    print("[Lab 2] Single-View to 3D 손실·평가·디코더 드릴 검증...")

    rng = np.random.default_rng(42)
    P = rng.normal(size=(2, 64, 3)).astype(np.float32)
    Q = P.copy()

    def chamfer_components_np(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        diff = a[:, :, None, :] - b[:, None, :, :]
        d2 = (diff ** 2).sum(axis=-1)
        src_to_tgt = float(d2.min(axis=2).mean(axis=1).mean())
        tgt_to_src = float(d2.min(axis=1).mean(axis=1).mean())
        return src_to_tgt, tgt_to_src

    def f1_at_thresh(a: np.ndarray, b: np.ndarray, tau: float = 0.05) -> float:
        diff = a[:, None, :] - b[None, :, :]
        d = np.sqrt((diff ** 2).sum(axis=-1))
        prec = (d.min(axis=1) < tau).mean()
        rec = (d.min(axis=0) < tau).mean()
        return 0.0 if (prec + rec) == 0 else float(2 * prec * rec / (prec + rec))

    s2t, t2s = chamfer_components_np(P, Q)
    assert (s2t + t2s) < 1e-12, "Chamfer distance of identical point clouds must be 0"
    assert abs(f1_at_thresh(P[0], Q[0], 0.05) - 1.0) < 1e-6, "F1@0.05 of identical clouds must be 1.0"
    assert abs(f1_at_thresh(P[0], Q[0] + 0.2, 0.05) - 0.0) < 1e-6, "F1@0.05 of far clouds must be 0.0"

    # 단방향 Chamfer 붕괴(Mode Collapse) 검증: 예측 점군 전체가 정답의 단 한 점으로 모여도 src->tgt == 0
    collapsed = np.broadcast_to(Q[:, :1, :], Q.shape).copy()
    one_way, rev_way = chamfer_components_np(collapsed, Q)
    assert one_way < 1e-12 and rev_way > 0.5, (
        f"One-way Chamfer collapse property failed: one_way={one_way}, rev_way={rev_way}"
    )

    print("  -> PASS (NumPy): 양방향/단방향 Chamfer 붕괴 및 F1@0.05 경계값 검증 완료.")

    if not HAS_TORCH:
        _print_torch_skip("Lab 2 PyTorch Chamfer autograd + VoxelDecoder32/PointCloudDecoder")
        return 1, 1

    # PyTorch Chamfer 기울기 검증
    src = torch.randn(2, 32, 3, requires_grad=True)
    tgt = torch.randn(2, 32, 3)
    dist_sq = torch.cdist(src, tgt) ** 2
    loss = (dist_sq.min(dim=2).values.mean(dim=1) + dist_sq.min(dim=1).values.mean(dim=1)).mean()
    loss.backward()
    assert src.grad is not None and torch.isfinite(src.grad).all(), "Chamfer gradient failed"

    # VoxelDecoder32 & PointCloudDecoder shape + backward 검증 (B=1 포함)
    class VoxelDecoder32(nn.Module):
        def __init__(self, feat_dim: int = 512):
            super().__init__()
            self.fc = nn.Linear(feat_dim, 64 * 4 * 4 * 4)
            self.deconv = nn.Sequential(
                nn.ConvTranspose3d(64, 32, 4, stride=2, padding=1),
                nn.GroupNorm(8, 32),
                nn.ReLU(inplace=True),
                nn.ConvTranspose3d(32, 16, 4, stride=2, padding=1),
                nn.GroupNorm(4, 16),
                nn.ReLU(inplace=True),
                nn.ConvTranspose3d(16, 1, 4, stride=2, padding=1),
            )

        def forward(self, feat: torch.Tensor) -> torch.Tensor:
            x = self.fc(feat).view(-1, 64, 4, 4, 4)
            return self.deconv(x)

    class PointCloudDecoder(nn.Module):
        def __init__(self, feat_dim: int = 512, n_points: int = 1000):
            super().__init__()
            self.n_points = n_points
            self.net = nn.Sequential(
                nn.Linear(feat_dim, 512),
                nn.ReLU(inplace=True),
                nn.Linear(512, n_points * 3),
            )

        def forward(self, feat: torch.Tensor) -> torch.Tensor:
            return self.net(feat).view(-1, self.n_points, 3)

    feat_b1 = torch.randn(1, 512, requires_grad=True)
    vox_dec = VoxelDecoder32()
    pc_dec = PointCloudDecoder(n_points=1000)

    vox_out = vox_dec(feat_b1)
    assert vox_out.shape == (1, 1, 32, 32, 32), f"Unexpected VoxelDecoder32 shape: {vox_out.shape}"
    vox_out.mean().backward()
    assert feat_b1.grad is not None and torch.isfinite(feat_b1.grad).all()

    feat_b2 = torch.randn(2, 512, requires_grad=True)
    pc_out = pc_dec(feat_b2)
    assert pc_out.shape == (2, 1000, 3), f"Unexpected PointCloudDecoder shape: {pc_out.shape}"
    pc_out.mean().backward()
    assert feat_b2.grad is not None and torch.isfinite(feat_b2.grad).all()

    print("  -> PASS (PyTorch): Chamfer 기울기 및 VoxelDecoder32/PointCloudDecoder shape·역전파 검증 완료.")
    return 2, 0


def verify_lab3() -> tuple[int, int]:
    """Lab 3 (Assignment 3): 유한/무한 delta 볼륨 렌더링 & 안전한 VolSDF NaN 방지 검증."""
    print("[Lab 3] 볼륨 렌더링 & NeRF/VolSDF 드릴 검증...")

    def volume_render_np(sigma: np.ndarray, rgb: np.ndarray, t_vals: np.ndarray, infinite_last_delta: bool = False):
        if infinite_last_delta:
            last_delta = 1e10
        else:
            last_delta = float(t_vals[1] - t_vals[0])
        deltas = np.diff(t_vals, append=t_vals[-1] + last_delta)
        alpha = 1.0 - np.exp(-sigma * deltas)
        T = np.cumprod(np.concatenate([[1.0], 1.0 - alpha[:-1]]))
        weights = T * alpha
        return float(np.sum(weights * rgb)), float(np.sum(weights))

    # 1. 균일 매질: sigma = 0.5, t in [0, 2], c = 1.0
    N = 256
    t_vals = np.linspace(0.0, 2.0, N)
    sigma = np.full(N, 0.5)
    rgb = np.ones(N)
    rgb_exact = 1.0 - math.exp(-1.0)

    rgb_finite, w_sum_finite = volume_render_np(sigma, rgb, t_vals, infinite_last_delta=False)
    assert abs(rgb_finite - rgb_exact) < 5e-3, f"Finite volume integral mismatch: {rgb_finite} vs {rgb_exact}"
    assert w_sum_finite <= 1.0 + 1e-6, "Weights sum exceeded 1.0!"

    # 무한 마지막 간격(불투명 배경 NeRF 규약)일 때 잔여 투과율 전량 흡수 검증
    rgb_inf, w_sum_inf = volume_render_np(sigma, rgb, t_vals, infinite_last_delta=True)
    assert abs(rgb_inf - 1.0) < 1e-6 and abs(w_sum_inf - 1.0) < 1e-6, (
        f"Infinite last_delta must absorb residual transmittance: rgb={rgb_inf}, w_sum={w_sum_inf}"
    )

    # 2. VolSDF 라플라스 CDF 밀도 변환 경계 및 극단값 오버플로 방지 검증
    def sdf_to_density_np(sd: np.ndarray, alpha_v: float = 10.0, beta: float = 0.05) -> np.ndarray:
        s = -np.asarray(sd, dtype=np.float32)
        psi = np.where(
            s <= 0,
            0.5 * np.exp(np.clip(s / beta, -80.0, 0.0)),
            1.0 - 0.5 * np.exp(np.clip(-s / beta, -80.0, 0.0)),
        )
        return alpha_v * psi

    assert abs(float(sdf_to_density_np(0.0, 10.0, 0.05)) - 5.0) < 1e-6, "VolSDF at surface must be 0.5 * alpha"
    assert abs(float(sdf_to_density_np(-10.0, 10.0, 0.05)) - 10.0) < 1e-5, "VolSDF deep inside must be alpha"
    assert abs(float(sdf_to_density_np(+10.0, 10.0, 0.05)) - 0.0) < 1e-5, "VolSDF far outside must be 0"
    extreme = sdf_to_density_np(np.array([-5.0, 0.0, 5.0], dtype=np.float32), 10.0, 0.05)
    assert np.isfinite(extreme).all(), "VolSDF extreme values produced NaN/Inf!"

    print(
        f"  -> PASS (NumPy): 유한({rgb_finite:.4f} vs {rgb_exact:.4f})·무한({rgb_inf:.4f}) 볼륨 적분 및 VolSDF 경계 검증 완료."
    )

    if not HAS_TORCH:
        _print_torch_skip("Lab 3 PyTorch safe sdf_to_density extreme-value backward NaN check")
        return 1, 1

    # PyTorch 안전 클램핑 sdf_to_density 극단값(|s|/beta = 100 > 88.7) 역전파 NaN 방지 검증
    sd = torch.tensor([-5.0, 0.0, 5.0], dtype=torch.float32, requires_grad=True)
    alpha_v, beta = 10.0, 0.05
    s = -sd
    psi = torch.where(
        s <= 0,
        0.5 * torch.exp(torch.clamp(s / beta, max=0.0)),
        1.0 - 0.5 * torch.exp(torch.clamp(-s / beta, max=0.0)),
    )
    density = alpha_v * psi
    density.sum().backward()
    assert torch.isfinite(density).all(), f"Non-finite density: {density}"
    assert sd.grad is not None and torch.isfinite(sd.grad).all(), f"NaN/Inf grad in sdf_to_density: {sd.grad}"

    print("  -> PASS (PyTorch): 안전 클램핑 sdf_to_density 극단값 역전파 NaN 없음 검증 완료.")
    return 2, 0


def verify_lab4() -> tuple[int, int]:
    """Lab 4 (Assignment 4, Spring 2025): 3DGS 공분산 PSD, near_plane 컬링, 가림 순서, SDS 기울기."""
    print("[Lab 4] 3DGS 공분산 투영·near_plane 컬링 & SDS 기울기 드릴 검증...")

    # 1. 공분산 PSD 및 2D 투영 검증
    rng = np.random.default_rng(7)
    q = rng.normal(size=(4,))
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])
    S = np.diag(np.exp(np.array([-1.0, -0.5, 0.2])))
    Sigma_w = (R @ S) @ (R @ S).T
    eig_w = np.linalg.eigvalsh(Sigma_w)
    assert np.all(eig_w > 0), f"3D covariance not positive definite: {eig_w}"

    fx = fy = 100.0
    xc, yc, zc = 0.2, -0.1, 2.5
    J = np.array([[fx / zc, 0.0, -fx * xc / (zc ** 2)], [0.0, fy / zc, -fy * yc / (zc ** 2)]])
    Sigma_2d = J @ Sigma_w @ J.T + 0.3 * np.eye(2)
    eig_2d = np.linalg.eigvalsh(Sigma_2d)
    assert np.all(eig_2d > 0) and np.allclose(Sigma_2d, Sigma_2d.T), "2D projected covariance invalid"

    # 2. near_plane 컬링 검증 (z <= near_plane 가우시안 제거)
    near_plane = 0.2
    z_samples = np.array([-1.5, 0.0, 0.15, 0.2, 0.5, 3.0])
    valid_mask = z_samples > near_plane
    assert np.array_equal(valid_mask, np.array([False, False, False, False, True, True])), (
        f"near_plane culling failed: {valid_mask}"
    )
    proj_scale = fx / z_samples[valid_mask]
    assert np.isfinite(proj_scale).all() and np.all(proj_scale > 0), "Culled projection scale invalid"

    # 3. 앞-뒤 가림(Occlusion) 알파 블렌딩 검증
    c_front, a_front = np.array([1.0, 0.0, 0.0]), 0.9
    c_back, a_back = np.array([0.0, 0.0, 1.0]), 0.9
    blended = a_front * c_front + (1.0 - a_front) * a_back * c_back
    assert blended[0] > 0.85 and blended[2] < 0.15, f"Front-to-back occlusion failed: {blended}"

    print("  -> PASS (NumPy): 3DGS 양의 정부호 공분산, near_plane 컬링, 가림 순서 검증 완료.")

    if not HAS_TORCH:
        _print_torch_skip("Lab 4 PyTorch SDS surrogate gradient check")
        return 1, 1

    # 4. SDS 대리 손실 기울기 검증
    latents = torch.randn(2, 4, 8, 8, requires_grad=True)
    noise_pred = torch.randn(2, 4, 8, 8)
    noise = torch.randn(2, 4, 8, 8)
    grad_expected = 1.5 * (noise_pred - noise)
    target = (latents - grad_expected).detach()
    loss = 0.5 * F.mse_loss(latents, target, reduction="sum") / latents.shape[0]
    loss.backward()
    assert torch.allclose(latents.grad, grad_expected / latents.shape[0], atol=1e-5), "SDS surrogate gradient mismatch!"

    print("  -> PASS (PyTorch): SDS 대리 손실 역전파 기울기 일치 검증 완료.")
    return 2, 0


def verify_lab4_f26() -> tuple[int, int]:
    """Lab 4-F26 (Assignment 4, Fall 2026): mini-LVSM Plücker 광선 & mini-VGGT 포인트맵 검증."""
    print("[Lab 4-F26] Fall 2026 Multi-View Transformers (mini-LVSM / mini-VGGT) 드릴 검증...")

    rng = np.random.default_rng(2026)

    # 1. mini-LVSM: Plücker ray (d, o x d) 직교성 및 원점 이동 불변성 검증
    B, V, H, W = 1, 3, 4, 4
    dirs = rng.normal(size=(B, V, H, W, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    origins = rng.normal(size=(B, V, 1, 1, 3))
    origins_grid = np.broadcast_to(origins, dirs.shape)
    moments = np.cross(origins_grid, dirs)
    plucker = np.concatenate([dirs, moments], axis=-1)
    assert plucker.shape == (B, V, H, W, 6), f"Unexpected Plücker shape: {plucker.shape}"
    # d . (o x d) == 0
    ortho = np.sum(dirs * moments, axis=-1)
    assert np.allclose(ortho, 0.0, atol=1e-6), f"Plücker orthogonality violated: max={np.max(np.abs(ortho))}"
    # 원점 이동 불변성: o' = o + lam * d -> o' x d == o x d
    lam = rng.uniform(-5.0, 5.0, size=(B, V, H, W, 1))
    shifted_moments = np.cross(origins_grid + lam * dirs, dirs)
    assert np.allclose(moments, shifted_moments, atol=1e-6), "Plücker origin-shift invariance failed!"

    # 2. mini-VGGT: 다중 시점 포인트맵 [B, V, P, 3] 및 첫 카메라 기준 SE(3) 불변성 검증
    P = H * W
    pts_world = rng.normal(size=(B, V, P, 3))
    # 임의의 강체 변환 (R_se3, t_se3) 생성 (QR 분해로 SO(3) 보장)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    t_se3 = rng.normal(size=(3,))

    # 첫 번째 카메라 pose (R0, t0)를 기준으로 포인트맵을 카메라 0 좌표계로 변환
    R0, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(R0) < 0:
        R0[:, 0] = -R0[:, 0]
    t0 = rng.normal(size=(3,))

    def to_cam0_frame(pts_w: np.ndarray, R_cam0: np.ndarray, t_cam0: np.ndarray) -> np.ndarray:
        return (pts_w - t_cam0) @ R_cam0  # R_cam0^T (p - t) in row-vector form

    pm_orig = to_cam0_frame(pts_world, R0, t0)
    # 월드 전체(점 + 카메라 0)에 동일 SE(3) 변환 적용
    pts_world_rot = pts_world @ Q.T + t_se3
    R0_rot = Q @ R0
    t0_rot = Q @ t0 + t_se3
    pm_rot = to_cam0_frame(pts_world_rot, R0_rot, t0_rot)

    assert pm_orig.shape == (B, V, P, 3), f"Unexpected mini-VGGT pointmap shape: {pm_orig.shape}"
    assert np.allclose(pm_orig, pm_rot, atol=1e-6), "mini-VGGT first-camera SE(3) invariance failed!"

    print("  -> PASS (NumPy): mini-LVSM Plücker 원점 불변성 및 mini-VGGT 포인트맵 shape·SE(3) 불변성 검증 완료.")

    if not HAS_TORCH:
        _print_torch_skip("Lab 4-F26 PyTorch mini-LVSM / mini-VGGT forward & gradient check")
        return 1, 1

    # PyTorch 경량 mini-LVSM / mini-VGGT 텐서 입출력·기울기 스모크 검증
    ray_tokens = torch.randn(B, V * P, 6, requires_grad=True)
    lvsm_proj = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 3))
    rgb_pred = lvsm_proj(ray_tokens).view(B, V, P, 3)
    assert rgb_pred.shape == (B, V, P, 3)
    rgb_pred.mean().backward()
    assert ray_tokens.grad is not None and torch.isfinite(ray_tokens.grad).all()

    img_tokens = torch.randn(B, V, P, 16, requires_grad=True)
    vggt_head = nn.Linear(16, 3)
    pm_pred = vggt_head(img_tokens)
    assert pm_pred.shape == (B, V, P, 3)
    pm_pred.mean().backward()
    assert img_tokens.grad is not None and torch.isfinite(img_tokens.grad).all()

    print("  -> PASS (PyTorch): mini-LVSM / mini-VGGT 입출력 shape 및 역전파 기울기 검증 완료.")
    return 2, 0


def verify_lab5() -> tuple[int, int]:
    """Lab 5 (Assignment 5): PointNet 순열 불변/등변성, 크리티컬 포인트, FPS, EdgeConv, 강건성."""
    print("[Lab 5] PointNet 순열 불변성·등변성·크리티컬 포인트·FPS·EdgeConv 드릴 검증...")

    rng = np.random.default_rng(0)
    B, N = 2, 128
    pts = rng.normal(size=(B, N, 3)).astype(np.float32)
    W = rng.normal(size=(3, 64)).astype(np.float32)
    perm = rng.permutation(N)

    # 1. NumPy 기반 대칭 함수 순열 불변성 & 크리티컬 포인트 비율 검증
    feat = np.maximum(0.0, pts @ W)           # [B, N, 64]
    feat_p = np.maximum(0.0, pts[:, perm, :] @ W)
    g1 = feat.max(axis=1)                     # [B, 64]
    g2 = feat_p.max(axis=1)
    assert np.allclose(g1, g2, atol=1e-6), "Symmetric max-pool permutation invariance failed!"

    crit_idx = np.unique(feat[0].argmax(axis=0))
    crit_ratio = len(crit_idx) / float(N)
    assert 0.0 < crit_ratio <= 1.0, f"Invalid critical point ratio: {crit_ratio}"
    # 크리티컬 포인트 부분집합만 넣어도 동일한 전역 특징이 복원되어야 함
    g_crit = feat[0, crit_idx, :].max(axis=0)
    assert np.allclose(g1[0], g_crit, atol=1e-6), "Critical point subset failed to reproduce global feature!"

    # 2. FPS (Farthest Point Sampling) 검증
    def fps_np(xyz: np.ndarray, n_samples: int) -> np.ndarray:
        n_pts = xyz.shape[0]
        selected = np.zeros(n_samples, dtype=np.int64)
        dists = np.full(n_pts, np.inf)
        farthest = 0
        for i in range(n_samples):
            selected[i] = farthest
            d = np.sum((xyz - xyz[farthest]) ** 2, axis=-1)
            dists = np.minimum(dists, d)
            farthest = int(np.argmax(dists))
        return selected

    M = 16
    fps_idx = fps_np(pts[0], M)
    assert len(np.unique(fps_idx)) == M, "FPS selected duplicate indices!"
    first_far = int(np.argmax(np.sum((pts[0] - pts[0, 0]) ** 2, axis=-1)))
    assert fps_idx[1] == first_far, "FPS second point must be farthest from seed!"

    # 3. EdgeConv k-NN 상대 엣지 특징 평행이동 불변성 검증
    k = 8
    d2 = np.sum((pts[0, :, None, :] - pts[0, None, :, :]) ** 2, axis=-1)
    knn_idx = np.argsort(d2, axis=-1)[:, :k]  # [N, k]
    rel_edge = pts[0, knn_idx] - pts[0, :, None, :]  # [N, k, 3]
    shift = np.array([5.0, -3.0, 2.0], dtype=np.float32)
    pts_shifted = pts[0] + shift
    rel_edge_shifted = pts_shifted[knn_idx] - pts_shifted[:, None, :]
    assert rel_edge.shape == (N, k, 3), f"Unexpected EdgeConv relative edge shape: {rel_edge.shape}"
    assert np.allclose(rel_edge, rel_edge_shifted, atol=1e-5), "EdgeConv (x_j - x_i) must be translation invariant!"

    # 4. 미세 노이즈 강건성 vs 90도 회전 민감도 검증
    noisy_pts = pts + rng.normal(scale=0.01, size=pts.shape).astype(np.float32)
    g_noisy = np.maximum(0.0, noisy_pts @ W).max(axis=1)
    cos_sim = float(np.sum(g1[0] * g_noisy[0]) / (np.linalg.norm(g1[0]) * np.linalg.norm(g_noisy[0]) + 1e-8))
    assert cos_sim > 0.95, f"Small jitter robustness too low: cos_sim={cos_sim}"

    print(
        f"  -> PASS (NumPy): 순열 불변성, 크리티컬 포인트({len(crit_idx)}/{N}={crit_ratio:.1%}), FPS, EdgeConv, 노이즈 강건성 검증 완료."
    )

    if not HAS_TORCH:
        _print_torch_skip("Lab 5 PyTorch PointNetCls/PointNetSeg eval() invariance & equivariance")
        return 1, 1

    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Conv1d(3, 64, 1), nn.ReLU(), nn.Conv1d(64, 128, 1), nn.ReLU()).eval()
    cls_head = nn.Linear(128, 3).eval()
    seg_head = nn.Conv1d(128 + 128, 6, 1).eval()

    x = torch.randn(2, 128, 3)
    perm_t = torch.randperm(128)
    x_perm = x[:, perm_t, :]

    with torch.no_grad():
        f = mlp(x.transpose(1, 2))               # [B, 128, N]
        g = f.max(dim=-1, keepdim=True).values   # [B, 128, 1]
        out_cls = cls_head(g.squeeze(-1))
        out_seg = seg_head(torch.cat([f, g.expand_as(f)], dim=1)).transpose(1, 2)

        f_p = mlp(x_perm.transpose(1, 2))
        g_p = f_p.max(dim=-1, keepdim=True).values
        out_cls_p = cls_head(g_p.squeeze(-1))
        out_seg_p = seg_head(torch.cat([f_p, g_p.expand_as(f_p)], dim=1)).transpose(1, 2)

    assert torch.allclose(out_cls, out_cls_p, atol=1e-5), "PointNetCls permutation invariance failed!"
    assert torch.allclose(out_seg[:, perm_t, :], out_seg_p, atol=1e-5), "PointNetSeg permutation equivariance failed!"
    print("  -> PASS (PyTorch): PointNet 분류 순열 불변성 & 분할 순열 등변성 검증 완료.")
    return 2, 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CMU 16-825 Ultralearning Lab Drills Verifier")
    parser.add_argument(
        "--lab",
        type=str,
        choices=["1", "2", "3", "4", "4-f26", "5"],
        default=None,
        help="검증할 특정 실습 번호 (1, 2, 3, 4, 4-f26, 5)",
    )
    args = parser.parse_args()

    labs = {
        "1": verify_lab1,
        "2": verify_lab2,
        "3": verify_lab3,
        "4": verify_lab4,
        "4-f26": verify_lab4_f26,
        "5": verify_lab5,
    }
    targets = [args.lab] if args.lab else ["1", "2", "3", "4", "4-f26", "5"]

    print(f"=== CMU 16-825 울트라 러닝 드릴 자동 검증 (PyTorch={'ON' if HAS_TORCH else 'OFF / NumPy-only'}) ===")
    if not HAS_TORCH:
        print("[INFO] PyTorch가 감지되지 않았습니다. NumPy 기하 드릴은 실행하고, PyTorch 전용 검증은 SKIP 처리합니다.")
        print(VENV_GUIDE)

    total_pass = 0
    total_skip = 0
    for k in targets:
        p, s = labs[k]()
        total_pass += p
        total_skip += s

    print(f"=== 요약: {total_pass} PASS, {total_skip} SKIP (실패 0) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
