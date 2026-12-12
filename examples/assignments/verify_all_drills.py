#!/usr/bin/env python3
"""
CMU 16-825 Ultralearning Lab Drills Verifier (Labs 1-5)
=======================================================
이 스크립트는 실습 1~5(Assignment 1~5)의 핵심 수학·텐서·기울기 불변량을
CPU 환경에서 수 초 내에 자동 검증합니다.

사용법:
    python examples/assignments/verify_all_drills.py           # 전체 5개 실습 검증
    python examples/assignments/verify_all_drills.py --lab 3   # 특정 실습만 검증
"""

import argparse
import math
import sys

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

import numpy as np


def verify_lab1():
    """Lab 1 (Assignment 1): Dolly Zoom 불변량, 정사면체 외향 법선, 상대 카메라 변환."""
    print("[Lab 1] PyTorch3D 렌더링 기초 드릴 검증...")

    # 1. Dolly Zoom: FOV가 5도 -> 120도 변할 때 투영 높이 일정 유지 검증
    h_obj = 1.0
    d0, fov0_deg = 3.0, 60.0
    half_width = d0 * math.tan(math.radians(fov0_deg) / 2.0)
    proj_heights = []
    for fov_deg in np.linspace(5.0, 120.0, 25):
        dist = half_width / math.tan(math.radians(fov_deg) / 2.0)
        # 정규화 이미지 평면 투영 높이 = h_obj / (2 * dist * tan(fov/2))
        proj_h = h_obj / (2.0 * dist * math.tan(math.radians(fov_deg) / 2.0))
        proj_heights.append(proj_h)
    assert np.var(proj_heights) < 1e-10, f"Dolly zoom projection height not constant: {np.var(proj_heights)}"

    # 2. 정사면체 정점/면 외향 법선 검증
    verts = np.array([
        [0.0, 1.0, 0.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [0.0, -1.0, -1.0],
    ], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    centroid = verts.mean(axis=0)
    for f in faces:
        v0, v1, v2 = verts[f[0]], verts[f[1]], verts[f[2]]
        normal = np.cross(v1 - v0, v2 - v0)
        face_center = (v0 + v1 + v2) / 3.0
        assert np.dot(normal, face_center - centroid) > 0, f"Inward-facing triangle detected: {f}"

    # 3. 상대 카메라 변환 (열벡터 vs PyTorch3D 행벡터 동치성)
    R0_col = np.eye(3)
    t0 = np.array([0.0, 0.0, 3.0])
    # 90도 Z축 롤
    R_rel_col = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t_rel = np.array([0.5, -0.5, 2.0])
    X_w = np.array([1.0, 2.0, 0.5])
    # 열벡터 방식
    X_c_col = R_rel_col @ (R0_col @ X_w + t0) + t_rel
    # PyTorch3D 행벡터 방식: R_new = R0_row @ R_rel_col.T, t_new = R_rel_col @ t0 + t_rel
    R0_row = R0_col.T
    R_new_row = R0_row @ R_rel_col.T
    t_new = R_rel_col @ t0 + t_rel
    X_c_row = X_w @ R_new_row + t_new
    assert np.allclose(X_c_col, X_c_row, atol=1e-6), "Row/Col relative camera transform mismatch!"

    print("  -> PASS: Dolly Zoom 불변량, 정사면체 외향 법선, 상대 카메라 변환 일치 확인.")


def verify_lab2():
    """Lab 2 (Assignment 2): 양방향 Chamfer Distance, F1@0.05 경계값, 디코더 Shape."""
    print("[Lab 2] Single-View to 3D 손실·평가 드릴 검증...")

    rng = np.random.default_rng(42)
    P = rng.normal(size=(2, 64, 3)).astype(np.float32)
    Q = P.copy()

    def chamfer_np(a, b):
        diff = a[:, :, None, :] - b[:, None, :, :]
        d2 = (diff ** 2).sum(axis=-1)
        return float((d2.min(axis=2).mean(axis=1) + d2.min(axis=1).mean(axis=1)).mean())

    def f1_at_thresh(a, b, tau=0.05):
        diff = a[:, None, :] - b[None, :, :]
        d = np.sqrt((diff ** 2).sum(axis=-1))
        prec = (d.min(axis=1) < tau).mean()
        rec = (d.min(axis=0) < tau).mean()
        return 0.0 if (prec + rec) == 0 else float(2 * prec * rec / (prec + rec))

    assert chamfer_np(P, Q) < 1e-12, "Chamfer distance of identical point clouds must be 0"
    assert abs(f1_at_thresh(P[0], Q[0], 0.05) - 1.0) < 1e-6, "F1@0.05 of identical clouds must be 1.0"
    assert abs(f1_at_thresh(P[0], Q[0] + 0.2, 0.05) - 0.0) < 1e-6, "F1@0.05 of far clouds must be 0.0"

    if HAS_TORCH:
        # 기울기 흐름 검증
        src = torch.randn(2, 32, 3, requires_grad=True)
        tgt = torch.randn(2, 32, 3)
        dist_sq = ((src.unsqueeze(2) - tgt.unsqueeze(1)) ** 2).sum(-1)
        loss = (dist_sq.min(2).values.mean(1) + dist_sq.min(1).values.mean(1)).mean()
        loss.backward()
        assert src.grad is not None and torch.isfinite(src.grad).all(), "Chamfer gradient failed"

    print("  -> PASS: Chamfer Distance 대칭성·기울기 및 F1@0.05 경계값 검증 완료.")


def verify_lab3():
    """Lab 3 (Assignment 3): 볼륨 렌더링 해석 적분 일치 및 VolSDF 경계 조건 검증."""
    print("[Lab 3] 볼륨 렌더링 & NeRF/VolSDF 드릴 검증...")

    # 균일 매질: sigma = 0.5, t in [0, 2], c = (1, 1, 1) -> 이론값 1 - exp(-1) = 0.63212056
    N = 256
    t_vals = np.linspace(0.0, 2.0, N)
    deltas = np.diff(t_vals, append=t_vals[-1] + (t_vals[1] - t_vals[0]))
    sigma = np.full(N, 0.5)
    alpha = 1.0 - np.exp(-sigma * deltas)
    T = np.cumprod(np.concatenate([[1.0], 1.0 - alpha[:-1]]))
    weights = T * alpha
    rgb_est = float(np.sum(weights * 1.0))
    rgb_exact = 1.0 - math.exp(-1.0)
    assert abs(rgb_est - rgb_exact) < 5e-3, f"Volume render integral mismatch: {rgb_est} vs {rgb_exact}"
    assert np.sum(weights) <= 1.0 + 1e-6, "Weights sum exceeded 1.0!"

    # VolSDF 라플라스 CDF 밀도 변환 경계 검증
    def sdf_to_density_np(sd, alpha_v=10.0, beta=0.05):
        s = -sd
        psi = np.where(s <= 0, 0.5 * np.exp(np.clip(s / beta, -50, 0)), 1.0 - 0.5 * np.exp(np.clip(-s / beta, -50, 0)))
        return alpha_v * psi

    assert abs(float(sdf_to_density_np(0.0, 10.0, 0.05)) - 5.0) < 1e-6, "VolSDF at surface must be 0.5 * alpha"
    assert abs(float(sdf_to_density_np(-10.0, 10.0, 0.05)) - 10.0) < 1e-5, "VolSDF deep inside must be alpha"
    assert abs(float(sdf_to_density_np(+10.0, 10.0, 0.05)) - 0.0) < 1e-5, "VolSDF far outside must be 0"

    print(f"  -> PASS: 볼륨 적분({rgb_est:.4f} vs 이론 {rgb_exact:.4f}) 및 VolSDF 경계 검증 완료.")


def verify_lab4():
    """Lab 4 (Assignment 4): 3DGS 공분산 양의 정부호성, 가림 순서, SDS 대리 손실 기울기."""
    print("[Lab 4] 3DGS 공분산 투영 & SDS 기울기 드릴 검증...")

    # 1. 공분산 PSD 및 2D 투영 검증
    rng = np.random.default_rng(7)
    q = rng.normal(size=(4,))
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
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

    # 2. 앞-뒤 가림(Occlusion) 알파 블렌딩 검증: 앞(빨강, alpha=0.9), 뒤(파랑, alpha=0.9)
    c_front, a_front = np.array([1.0, 0.0, 0.0]), 0.9
    c_back, a_back = np.array([0.0, 0.0, 1.0]), 0.9
    blended = a_front * c_front + (1.0 - a_front) * a_back * c_back
    assert blended[0] > 0.85 and blended[2] < 0.15, f"Front-to-back occlusion failed: {blended}"

    # 3. SDS 대리 손실 기울기 검증 (PyTorch 설치 시)
    if HAS_TORCH:
        latents = torch.randn(2, 4, 8, 8, requires_grad=True)
        noise_pred = torch.randn(2, 4, 8, 8)
        noise = torch.randn(2, 4, 8, 8)
        grad_expected = 1.5 * (noise_pred - noise)
        target = (latents - grad_expected).detach()
        loss = 0.5 * F.mse_loss(latents, target, reduction="sum") / latents.shape[0]
        loss.backward()
        assert torch.allclose(latents.grad, grad_expected / latents.shape[0], atol=1e-5), "SDS surrogate gradient mismatch!"

    print("  -> PASS: 3DGS 양의 정부호 공분산, 가림 순서, SDS 대리 기울기 검증 완료.")


def verify_lab5():
    """Lab 5 (Assignment 5): PointNet 순열 불변성(분류) & 순열 등변성(분할) 검증."""
    print("[Lab 5] PointNet 순열 불변성·등변성 드릴 검증...")

    if not HAS_TORCH:
        # NumPy 기반 대칭 함수 순열 불변성 검증
        rng = np.random.default_rng(0)
        pts = rng.normal(size=(2, 128, 3))
        W = rng.normal(size=(3, 64))
        perm = rng.permutation(128)
        f1 = np.maximum(0, pts @ W).max(axis=1)
        f2 = np.maximum(0, pts[:, perm, :] @ W).max(axis=1)
        assert np.allclose(f1, f2, atol=1e-6), "Permutation invariance failed!"
        print("  -> PASS (NumPy fallback): 대칭 max-pooling 순열 불변성 검증 완료.")
        return

    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Conv1d(3, 64, 1), nn.ReLU(), nn.Conv1d(64, 128, 1), nn.ReLU()).eval()
    cls_head = nn.Linear(128, 3).eval()
    seg_head = nn.Conv1d(128 + 128, 6, 1).eval()

    x = torch.randn(2, 128, 3)
    perm = torch.randperm(128)
    x_perm = x[:, perm, :]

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
    assert torch.allclose(out_seg[:, perm, :], out_seg_p, atol=1e-5), "PointNetSeg permutation equivariance failed!"
    print("  -> PASS: PointNet 분류 순열 불변성 & 분할 순열 등변성 검증 완료.")


def main():
    parser = argparse.ArgumentParser(description="CMU 16-825 Ultralearning Lab Drills Verifier")
    parser.add_argument("--lab", type=int, choices=[1, 2, 3, 4, 5], default=None, help="검증할 특정 실습 번호 (1-5)")
    args = parser.parse_args()

    labs = {1: verify_lab1, 2: verify_lab2, 3: verify_lab3, 4: verify_lab4, 5: verify_lab5}
    targets = [args.lab] if args.lab else [1, 2, 3, 4, 5]

    print(f"=== CMU 16-825 울트라 러닝 드릴 자동 검증 (PyTorch={'ON' if HAS_TORCH else 'OFF/NumPy'}) ===")
    for k in targets:
        labs[k]()
    print("=== 모든 선택된 드릴 검증을 통과했습니다! ===")


if __name__ == "__main__":
    main()
