"""Generate 8 unified publication-style figures for CMU 16-825 Learning for 3D Vision book."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle, Circle

OUT_DIR = Path(__file__).resolve().parent.parent / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Unified textbook palette matching existing figures
BLUE = "#3b6ea5"
BLUE_LIGHT = "#dbeafe"
RED = "#e05252"
RED_LIGHT = "#fee2e2"
GREEN = "#2e7d32"
GREEN_LIGHT = "#dcfce7"
AMBER = "#d97706"
AMBER_LIGHT = "#fef3c7"
PURPLE = "#6b4c9a"
PURPLE_LIGHT = "#ede9fe"
SLATE = "#334155"
GRAY = "#64748b"
BG_LIGHT = "#f8fafc"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#cbd5e1",
    "grid.alpha": 0.45,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})


def draw_box(ax, x, y, w, h, text, fc=BLUE_LIGHT, ec=BLUE, fontsize=9.2,
             text_color="#0f172a", bold=False, lw=1.3, radius=0.04):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.015,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        color=text_color, fontweight="bold" if bold else "normal",
        zorder=4, linespacing=1.25
    )


def draw_arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.5, style="-|>", rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=13,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=5
    )
    ax.add_patch(arr)


# =============================================================================
# Figure 1: Ch 01 — Projection Ambiguity & 4 Pillars of 3D Vision
# =============================================================================
def make_ch01_projection_ambiguity():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # (a) Scale-Depth Ambiguity
    ax1.set_title("(a) Scale-Depth Ambiguity in Pinhole Projection")
    ax1.set_xlim(-0.3, 6.2)
    ax1.set_ylim(-2.25, 2.35)
    ax1.set_xlabel("Depth $Z_c$ (Optical Axis)")
    ax1.set_ylabel("Height $Y_c$")
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Optical axis
    ax1.axhline(0, color=GRAY, lw=0.9, ls=":")
    # Camera center O
    ax1.scatter([0], [0], color=SLATE, s=65, zorder=6)
    ax1.text(0.05, -0.35, r"Camera Center $O$", fontsize=8.8, fontweight="bold", color=SLATE)

    # Virtual image plane Z = f = 1.2
    f = 1.2
    ax1.plot([f, f], [-1.3, 1.3], color=SLATE, lw=2.2, zorder=4)
    ax1.text(f, 1.45, "Image Plane\n($Z = f$)", ha="center", fontsize=8.6, fontweight="bold", color=SLATE)

    # Projection rays for slope +-0.32
    slope = 0.32
    zs = np.array([0.0, 5.7])
    ax1.plot(zs, slope * zs, color=AMBER, lw=1.4, ls="--", zorder=2)
    ax1.plot(zs, -slope * zs, color=AMBER, lw=1.4, ls="--", zorder=2)

    # Projected 2D interval on image plane
    ax1.plot([f, f], [-slope * f, slope * f], color=RED, lw=4.5, zorder=5, label="Identical 2D Projection")

    # Small near object at Z=2.5
    z1 = 2.5
    h1 = slope * z1
    rect1 = Rectangle((z1 - 0.12, -h1), 0.24, 2 * h1, fc=BLUE_LIGHT, ec=BLUE, lw=1.8, zorder=4)
    ax1.add_patch(rect1)
    ax1.text(z1, h1 + 0.16, "Near Small Object\n$(Y_1, Z_1)$", ha="center", fontsize=8.4, color=BLUE, fontweight="bold")

    # Large far object at Z=5.0 (2x scale, 2x depth)
    z2 = 5.0
    h2 = slope * z2
    rect2 = Rectangle((z2 - 0.22, -h2), 0.44, 2 * h2, fc=GREEN_LIGHT, ec=GREEN, lw=1.8, zorder=4)
    ax1.add_patch(rect2)
    ax1.text(z2, h2 + 0.16, "Far 2x Object\n$(2Y_1, 2Z_1)$", ha="center", fontsize=8.4, color=GREEN, fontweight="bold")

    ax1.text(2.85, -1.96, r"$v = f_y \frac{s Y_c}{s Z_c} + c_y = f_y \frac{Y_c}{Z_c} + c_y$  (invariant to scale $s > 0$)",
             ha="center", fontsize=8.9, bbox=dict(boxstyle="round,pad=0.3", fc=AMBER_LIGHT, ec=AMBER, lw=1.0))
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.95)

    # (b) 4 Recurring Questions of 3D Vision
    ax2.set_title("(b) Four Core Axes of Learning for 3D Vision")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")

    draw_box(ax2, 0.4, 5.4, 4.3, 3.6,
             "1. 3D Representation\n\nVoxel / Point Cloud\nMesh / SDF / 3DGS",
             fc=BLUE_LIGHT, ec=BLUE, fontsize=9.0, bold=False, radius=0.35)
    draw_box(ax2, 5.3, 5.4, 4.3, 3.6,
             "2. 2D-3D Connection\n\nPinhole Camera K[R|t]\nDiff. Raster & Vol. Render",
             fc=GREEN_LIGHT, ec=GREEN, fontsize=9.0, bold=False, radius=0.35)
    draw_box(ax2, 0.4, 0.9, 4.3, 3.6,
             "3. Supervision & Priors\n\nMulti-View / Depth / Mask\nDiffusion & 3D Datasets",
             fc=AMBER_LIGHT, ec=AMBER, fontsize=9.0, bold=False, radius=0.35)
    draw_box(ax2, 5.3, 0.9, 4.3, 3.6,
             "4. Geometric Bias\n\nEpipolar / SO(3) / Plucker\nPerm. Equivariance / LBO",
             fc=PURPLE_LIGHT, ec=PURPLE, fontsize=9.0, bold=False, radius=0.35)

    draw_arrow(ax2, 4.75, 7.2, 5.25, 7.2, color=SLATE)
    draw_arrow(ax2, 7.45, 5.35, 7.45, 4.55, color=SLATE)
    draw_arrow(ax2, 5.25, 2.7, 4.75, 2.7, color=SLATE)
    draw_arrow(ax2, 2.55, 4.55, 2.55, 5.35, color=SLATE)

    fig.tight_layout(pad=1.5)
    fig.savefig(OUT_DIR / "fig_l3dv_ch01_projection_ambiguity.png")
    plt.close(fig)


# =============================================================================
# Figure 2: Ch 03 — Camera Coordinate Systems (OpenCV, OpenGL, PyTorch3D) & W2C/C2W
# =============================================================================
def make_ch03_camera_coords():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.05, 1.35], "wspace": 0.12})

    # (a) W2C / C2W & Intrinsics pipeline
    ax1.set_title("(a) W2C / C2W & Pinhole Projection Pipeline")
    ax1.set_xlim(0, 10.6)
    ax1.set_ylim(0, 10)
    ax1.axis("off")

    draw_box(ax1, 0.2, 7.2, 3.4, 2.0, "World Frame\n" + r"$\mathbf{X}_w \in \mathbb{R}^3$",
             fc=BLUE_LIGHT, ec=BLUE, fontsize=9.2, radius=0.3)
    draw_box(ax1, 6.4, 7.2, 3.8, 2.0, "Camera Frame\n" + r"$\mathbf{X}_c = R\mathbf{X}_w + \mathbf{t}$",
             fc=GREEN_LIGHT, ec=GREEN, fontsize=9.2, radius=0.3)
    draw_box(ax1, 6.4, 3.8, 3.8, 1.9, "Normalized Plane\n" + r"$(X_c/Z_c,\; Y_c/Z_c,\; 1)$",
             fc=AMBER_LIGHT, ec=AMBER, fontsize=8.9, radius=0.3)
    draw_box(ax1, 6.4, 0.6, 3.8, 1.9, "Pixel Coords\n" + r"$(u, v)^\top = K \mathbf{X}_c / Z_c$",
             fc=PURPLE_LIGHT, ec=PURPLE, fontsize=8.9, radius=0.3)

    # W2C forward and C2W backward
    draw_arrow(ax1, 3.68, 8.55, 6.32, 8.55, color=BLUE, lw=1.7)
    ax1.text(5.0, 9.15, "W2C: $[R | t]$", ha="center", fontsize=8.2, color=BLUE, fontweight="bold")
    draw_arrow(ax1, 6.32, 7.8, 3.68, 7.8, color=RED, lw=1.5, ls="--")
    ax1.text(5.0, 7.15, "C2W: $[R^T | -R^T t]$", ha="center", fontsize=7.9, color=RED, fontweight="bold")

    draw_arrow(ax1, 8.3, 7.15, 8.3, 5.75, color=SLATE, lw=1.6)
    ax1.text(9.45, 6.45, "Divide by\n$Z_c > 0$", ha="center", va="center", fontsize=8.0, color=SLATE)
    draw_arrow(ax1, 8.3, 3.75, 8.3, 2.55, color=SLATE, lw=1.6)
    ax1.text(9.35, 3.15, "Apply $K$", ha="center", fontsize=8.2, color=SLATE)

    draw_box(ax1, 0.2, 1.1, 4.9, 3.9,
             "Camera Center in World:\n"
             r"$\mathbf{C}_w = -R^\top \mathbf{t}$" + "\n\n"
             "Row-Vector (PyTorch3D):\n"
             r"$\mathbf{X}_c = \mathbf{X}_w R_{\mathrm{p3d}} + \mathbf{t}$",
             fc=BG_LIGHT, ec=GRAY, fontsize=8.3, radius=0.3)

    # (b) 3 Camera Coordinate Systems
    ax2.set_title("(b) Camera Axes: OpenCV vs. OpenGL vs. PyTorch3D")
    ax2.set_xlim(0, 15.6)
    ax2.set_ylim(0, 10)
    ax2.axis("off")

    def draw_triad(cx, cy, title, subtitle, vx, vy, vz, lx, ly, lz):
        card = FancyBboxPatch((cx - 2.25, 1.5), 4.5, 7.7,
                              boxstyle="round,pad=0.1,rounding_size=0.35",
                              fc=BG_LIGHT, ec="#cbd5e1", lw=1.1, zorder=1)
        ax2.add_patch(card)
        ax2.text(cx, 8.65, title, ha="center", va="center", fontsize=9.6, fontweight="bold", color=SLATE)
        ax2.text(cx, 7.9, subtitle, ha="center", va="center", fontsize=7.8, color=GRAY)
        ax2.scatter([cx], [cy], color=SLATE, s=30, zorder=5)
        for (dx, dy), col, lbl in [(vx, RED, lx), (vy, GREEN, ly), (vz, BLUE, lz)]:
            draw_arrow(ax2, cx, cy, cx + dx, cy + dy, color=col, lw=2.2)
            ax2.text(cx + dx * 1.28, cy + dy * 1.24, lbl, ha="center", va="center",
                     fontsize=8.2, fontweight="bold", color=col)

    draw_triad(2.6, 4.7, "OpenCV / COLMAP", "+X Right, +Y Down, +Z Fwd",
               (1.3, 0.0), (0.0, -1.5), (0.8, 0.8), "+X", "+Y", "+Z (Fwd)")
    draw_triad(7.8, 4.7, "OpenGL / NeRF", "+X Right, +Y Up, -Z Fwd",
               (1.3, 0.0), (0.0, 1.5), (-0.8, -0.8), "+X", "+Y", "+Z (Back)")
    draw_triad(13.0, 4.7, "PyTorch3D NDC", "+X Left, +Y Up, +Z Fwd",
               (-1.3, 0.0), (0.0, 1.5), (0.8, 0.8), "+X", "+Y", "+Z (Fwd)")

    ax2.text(4.3, 0.55, r"CV $\leftrightarrow$ GL: $\mathrm{diag}(1, -1, -1)$",
             ha="center", fontsize=8.4, color=SLATE,
             bbox=dict(boxstyle="round,pad=0.25", fc=BLUE_LIGHT, ec=BLUE, lw=0.9))
    ax2.text(11.3, 0.55, r"CV $\leftrightarrow$ P3D: $\mathrm{diag}(-1, -1, 1)$",
             ha="center", fontsize=8.4, color=SLATE,
             bbox=dict(boxstyle="round,pad=0.25", fc=PURPLE_LIGHT, ec=PURPLE, lw=0.9))

    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.04, wspace=0.10)
    fig.savefig(OUT_DIR / "fig_l3dv_ch03_camera_coords.png")
    plt.close(fig)


# =============================================================================
# Figure 3: Ch 03 — Hard vs. Soft Rasterization Coverage & Gradients
# =============================================================================
def make_ch03_soft_rasterization():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1))

    x = np.linspace(-2.5, 2.5, 600)
    # 1D interval [-1, 1]: signed distance inside > 0
    d = 1.0 - np.abs(x)
    hard = (d >= 0).astype(float)
    sig_wide = 1.0 / (1.0 + np.exp(-d / 0.28))
    sig_sharp = 1.0 / (1.0 + np.exp(-d / 0.08))

    # (a) Coverage probability
    ax1.set_title("(a) Triangle Coverage Function (1D Cross-Section)")
    ax1.plot(x, hard, color=SLATE, lw=2.2, ls="--", label="Hard Rasterization (Step)")
    ax1.plot(x, sig_sharp, color=BLUE, lw=2.2, label=r"Soft Rasterizer ($\tau = 0.08$)")
    ax1.plot(x, sig_wide, color=RED, lw=2.2, label=r"Soft Rasterizer ($\tau = 0.28$)")
    ax1.axvline(-1.0, color=GRAY, lw=0.9, ls=":")
    ax1.axvline(1.0, color=GRAY, lw=0.9, ls=":")
    ax1.set_xlabel("Pixel Coordinate $x$ (Triangle Edges at $x = \\pm 1$)")
    ax1.set_ylabel("Coverage Probability $D(x)$")
    ax1.set_ylim(-0.08, 1.15)
    ax1.grid(True)
    ax1.legend(loc="lower center", fontsize=8.5, framealpha=0.95)

    # (b) Gradient magnitude wrt boundary shift
    ax2.set_title(r"(b) Boundary Gradient Magnitude $|\partial D / \partial x|$")
    grad_sharp = (sig_sharp * (1 - sig_sharp)) / 0.08
    grad_wide = (sig_wide * (1 - sig_wide)) / 0.28
    ax2.plot(x, np.zeros_like(x), color=SLATE, lw=2.0, ls="--", label="Hard: 0 a.e. (Dirac $\\delta$ at edge)")
    ax2.plot(x, grad_sharp, color=BLUE, lw=2.2, label=r"Soft ($\tau = 0.08$): Sharp & Local")
    ax2.fill_between(x, 0, grad_sharp, color=BLUE, alpha=0.14)
    ax2.plot(x, grad_wide, color=RED, lw=2.2, label=r"Soft ($\tau = 0.28$): Wide Support")
    ax2.fill_between(x, 0, grad_wide, color=RED, alpha=0.14)
    ax2.annotate("Effective gradient band\naround silhouette edge",
                 xy=(1.0, 1.0), xytext=(1.35, 2.1),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.3),
                 fontsize=8.5, color=RED, fontweight="bold")
    ax2.set_xlabel("Pixel Coordinate $x$")
    ax2.set_ylabel(r"$|\partial D / \partial x|$")
    ax2.set_ylim(-0.1, 3.55)
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8.3, framealpha=0.95)

    fig.tight_layout(pad=1.4)
    fig.savefig(OUT_DIR / "fig_l3dv_ch03_soft_rasterization.png")
    plt.close(fig)


# =============================================================================
# Figure 4: Ch 05 — SMPL Kinematic Tree & LBS Candy-Wrapper Collapse vs DQS
# =============================================================================
def make_ch05_smpl_lbs():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # (a) Simplified SMPL Kinematic Tree
    ax1.set_title("(a) SMPL Kinematic Tree (Parent-to-Child Chain)")
    ax1.set_xlim(-3.2, 3.2)
    ax1.set_ylim(-1.15, 6.1)
    ax1.axis("off")

    joints = {
        "Pelvis (0)": (0.0, 2.6, RED),
        "Spine (3,6,9)": (0.0, 3.9, BLUE),
        "Head (15)": (0.0, 5.4, BLUE),
        "L-Shld": (-1.2, 4.4, GREEN),
        "L-Elb": (-2.0, 3.4, GREEN),
        "L-Wrst": (-2.5, 2.3, GREEN),
        "R-Shld": (1.2, 4.4, GREEN),
        "R-Elb": (2.0, 3.4, GREEN),
        "R-Wrst": (2.5, 2.3, GREEN),
        "L-Hip": (-0.9, 1.8, PURPLE),
        "L-Knee": (-1.1, 0.8, PURPLE),
        "L-Ank": (-1.2, -0.1, PURPLE),
        "R-Hip": (0.9, 1.8, PURPLE),
        "R-Knee": (1.1, 0.8, PURPLE),
        "R-Ank": (1.2, -0.1, PURPLE),
    }
    edges = [
        ("Pelvis (0)", "Spine (3,6,9)"), ("Spine (3,6,9)", "Head (15)"),
        ("Spine (3,6,9)", "L-Shld"), ("L-Shld", "L-Elb"), ("L-Elb", "L-Wrst"),
        ("Spine (3,6,9)", "R-Shld"), ("R-Shld", "R-Elb"), ("R-Elb", "R-Wrst"),
        ("Pelvis (0)", "L-Hip"), ("L-Hip", "L-Knee"), ("L-Knee", "L-Ank"),
        ("Pelvis (0)", "R-Hip"), ("R-Hip", "R-Knee"), ("R-Knee", "R-Ank"),
    ]
    for u, v in edges:
        x1, y1, _ = joints[u]
        x2, y2, _ = joints[v]
        ax1.plot([x1, x2], [y1, y2], color=SLATE, lw=2.0, zorder=2)

    for name, (x, y, col) in joints.items():
        ax1.scatter([x], [y], color=col, s=80, edgecolors="white", linewidth=1.2, zorder=4)
        if "Head" in name:
            ax1.text(x, y + 0.36, name, fontsize=8.2, ha="center", va="center", color=SLATE, fontweight="bold")
        elif "Ank" in name:
            ax1.text(x, y - 0.30, name, fontsize=8.0, ha="center", va="center", color=SLATE)
        elif "Spine" in name:
            ax1.text(x - 0.16, y - 0.35, name, fontsize=8.0, ha="right", va="center", color=SLATE)
        elif "Pelvis" in name:
            ax1.text(x + 0.24, y, name, fontsize=8.2, ha="left", va="center", color=RED, fontweight="bold")
        else:
            offset_x = -0.32 if x < 0 else 0.32
            ha = "right" if x < 0 else "left"
            ax1.text(x + offset_x, y, name, fontsize=8.0, ha=ha, va="center", color=SLATE)

    ax1.text(0.0, -0.82, r"$G_k(\theta) = \prod_{j \in A(k)} T_j(\theta_j)$ (24 joints)",
             ha="center", fontsize=8.6, color=SLATE,
             bbox=dict(boxstyle="round,pad=0.25", fc=BLUE_LIGHT, ec=BLUE, lw=0.9))

    # (b) LBS Candy-Wrapper Collapse vs DQS
    ax2.set_title("(b) Cross-Section Radius Under Twist Angle (LBS vs. DQS)")
    phi_deg = np.linspace(0, 180, 300)
    phi_rad = np.deg2rad(phi_deg)
    # 50/50 blend between R(0) and R(phi): ||0.5 I + 0.5 R(phi)|| = cos(phi/2)
    r_lbs = np.cos(phi_rad / 2.0)
    r_dqs = np.ones_like(phi_deg)

    ax2.plot(phi_deg, r_dqs, color=GREEN, lw=2.5, label="Dual Quaternion Skinning (DQS)")
    ax2.plot(phi_deg, r_lbs, color=RED, lw=2.5, label=r"Linear Blend Skinning: $r(\phi) = \cos(\phi/2)$")
    ax2.fill_between(phi_deg, r_lbs, r_dqs, color=RED, alpha=0.12, label="Volume / Radius Shrinkage")

    ax2.scatter([180], [0], color=RED, s=55, zorder=5)
    ax2.annotate("Candy-Wrapper Collapse\n($180^\\circ \\Rightarrow r = 0$)",
                 xy=(179, 0.02), xytext=(82, 0.25),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.4),
                 fontsize=8.5, color=RED, fontweight="bold")
    ax2.set_xlabel(r"Joint Twist Angle $\phi$ (degrees)")
    ax2.set_ylabel("Normalized Cross-Section Radius")
    ax2.set_xlim(0, 188)
    ax2.set_ylim(-0.08, 1.18)
    ax2.grid(True)
    ax2.legend(loc="lower left", fontsize=8.5, framealpha=0.95)

    fig.tight_layout(pad=1.4)
    fig.savefig(OUT_DIR / "fig_l3dv_ch05_smpl_lbs.png")
    plt.close(fig)


# =============================================================================
# Figure 5: Ch 06 — NeRF Pipeline & Coarse-to-Fine Hierarchical Sampling
# =============================================================================
def make_ch06_nerf_pipeline():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 5.6), gridspec_kw={"height_ratios": [1.0, 1.15]})

    # (a) NeRF Pipeline
    ax1.set_title("(a) NeRF Differentiable Volume Rendering Pipeline")
    ax1.set_xlim(0, 14)
    ax1.set_ylim(0, 3.6)
    ax1.axis("off")

    draw_box(ax1, 0.2, 1.1, 2.3, 1.5, "1. Cast Ray\n" + r"$\mathbf{r}(t)=\mathbf{o}+t\mathbf{d}$" + "\nSample $N$ pts",
             fc=BLUE_LIGHT, ec=BLUE, fontsize=8.8, radius=0.25)
    draw_box(ax1, 3.0, 1.1, 2.3, 1.5, "2. Fourier PE\n" + r"$\gamma(\mathbf{x}),\,\gamma(\mathbf{d})$" + "\nHigh-Freq Lift",
             fc=PURPLE_LIGHT, ec=PURPLE, fontsize=8.8, radius=0.25)
    draw_box(ax1, 5.8, 1.1, 2.5, 1.5, "3. NeRF MLP\n" + r"$\sigma(\mathbf{x})$ (view-indep.)" + "\n" + r"$\mathbf{c}(\mathbf{x},\mathbf{d})$ (view-dep.)",
             fc=GREEN_LIGHT, ec=GREEN, fontsize=8.6, radius=0.25)
    draw_box(ax1, 8.8, 1.1, 2.5, 1.5, "4. Vol. Render\n" + r"$\hat{C}=\Sigma\, T_i \alpha_i \mathbf{c}_i$" + "\nExclusive cumprod",
             fc=AMBER_LIGHT, ec=AMBER, fontsize=8.6, radius=0.25)
    draw_box(ax1, 11.8, 1.1, 2.0, 1.5, "5. RGB Loss\n" + r"$\|\hat{C} - C_{\mathrm{GT}}\|_2^2$" + "\nBackprop to MLP",
             fc=RED_LIGHT, ec=RED, fontsize=8.6, radius=0.25)

    for x1, x2 in [(2.55, 2.95), (5.35, 5.75), (8.35, 8.75), (11.35, 11.75)]:
        draw_arrow(ax1, x1, 1.85, x2, 1.85, color=SLATE, lw=1.6)
    draw_arrow(ax1, 12.8, 1.05, 7.05, 1.05, color=RED, lw=1.4, rad=-0.16, ls="--")
    ax1.text(9.9, 0.22, "Differentiable Gradients Flow End-to-End", ha="center",
             fontsize=8.5, color=RED, fontweight="bold")

    # (b) Coarse-to-Fine Hierarchical Sampling
    ax2.set_title("(b) Coarse-to-Fine Hierarchical Sampling Along a Single Ray")
    t = np.linspace(0.5, 4.5, 500)
    pdf = 0.85 * np.exp(-((t - 2.6) / 0.22) ** 2) + 0.25 * np.exp(-((t - 1.5) / 0.18) ** 2)
    pdf = pdf / pdf.max()

    ax2.plot(t, pdf, color=BLUE, lw=2.3, label="Coarse Weight PDF $w_i = T_i \\alpha_i$")
    ax2.fill_between(t, 0, pdf, color=BLUE, alpha=0.14)

    # Coarse uniform stratified samples
    rng = np.random.default_rng(7)
    t_coarse = np.linspace(0.65, 4.35, 16) + rng.uniform(-0.07, 0.07, 16)
    ax2.scatter(t_coarse, np.full_like(t_coarse, 1.18), color=GRAY, s=36, zorder=5,
                label=r"Coarse Stratified Samples ($N_c$ uniform)")
    ax2.axhline(1.18, color=GRAY, lw=0.7, ls=":")

    # Fine inverse-CDF samples concentrated around peaks
    cdf = np.cumsum(pdf + 0.03)
    cdf /= cdf[-1]
    u = np.linspace(0.03, 0.97, 24)
    t_fine = np.interp(u, cdf, t)
    ax2.scatter(t_fine, np.full_like(t_fine, -0.14), color=RED, marker="^", s=42, zorder=5,
                label=r"Fine Resampled Points ($N_f$ via Inverse-CDF)")
    ax2.axhline(-0.14, color=RED, lw=0.7, ls=":")

    ax2.annotate("Dense samples concentrated\nat object surface",
                 xy=(2.6, -0.12), xytext=(3.15, 0.48),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.4),
                 fontsize=8.7, color=RED, fontweight="bold")
    ax2.set_xlabel("Ray Depth $t$ (from $t_n$ to $t_f$)")
    ax2.set_ylabel("Normalized Weight / Samples")
    ax2.set_xlim(0.45, 4.55)
    ax2.set_ylim(-0.32, 1.38)
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8.4, framealpha=0.95)

    fig.tight_layout(pad=1.3)
    fig.savefig(OUT_DIR / "fig_l3dv_ch06_nerf_pipeline.png")
    plt.close(fig)


# =============================================================================
# Figure 6: Ch 07 — 3DGS Ellipsoid Projection & Tile-Based Rasterization
# =============================================================================
def make_ch07_3dgs_splatting():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 4.3), gridspec_kw={"width_ratios": [1.1, 1.15]})

    # (a) 3D Gaussian -> 2D Screen Splat via Jacobian J
    ax1.set_title(r"(a) 3D Ellipsoid Projection via Affine Jacobian $J$")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 8)
    ax1.axis("off")

    # 3D Gaussians on right
    e1 = Ellipse((7.6, 5.6), 2.5, 1.2, angle=28, fc=BLUE_LIGHT, ec=BLUE, lw=1.8, alpha=0.85, zorder=3)
    e2 = Ellipse((6.8, 3.0), 2.1, 1.4, angle=-22, fc=GREEN_LIGHT, ec=GREEN, lw=1.8, alpha=0.85, zorder=3)
    ax1.add_patch(e1)
    ax1.add_patch(e2)
    ax1.scatter([7.6, 6.8], [5.6, 3.0], color=[BLUE, GREEN], s=30, zorder=5)
    ax1.text(7.6, 6.9, r"3D Gaussian $\mathcal{N}(\boldsymbol{\mu}_k, \Sigma_k)$" + "\n" + r"$\Sigma = R S S^\top R^\top$",
             ha="center", fontsize=8.7, color=BLUE, fontweight="bold")

    # Camera origin on left
    ax1.scatter([0.6], [4.0], color=SLATE, s=65, zorder=6)
    ax1.text(0.6, 3.35, "Camera\n$O$", ha="center", fontsize=8.6, fontweight="bold", color=SLATE)

    # Image plane at x = 3.2
    ax1.plot([3.2, 3.2], [1.2, 7.0], color=SLATE, lw=2.3, zorder=4)
    ax1.text(3.2, 7.35, "2D Image Plane", ha="center", fontsize=8.8, fontweight="bold", color=SLATE)

    # Rays & projected 2D splats
    ax1.plot([0.6, 7.6], [4.0, 5.6], color=BLUE, lw=1.2, ls="--")
    ax1.plot([0.6, 6.8], [4.0, 3.0], color=GREEN, lw=1.2, ls="--")
    s1 = Ellipse((3.2, 4.6), 0.35, 1.05, angle=0, fc=BLUE, ec=BLUE, alpha=0.45, zorder=5)
    s2 = Ellipse((3.2, 3.58), 0.35, 0.95, angle=0, fc=GREEN, ec=GREEN, alpha=0.45, zorder=5)
    ax1.add_patch(s1)
    ax1.add_patch(s2)

    ax1.text(5.1, 0.65, r"$\Sigma_{2D} = J R_{\mathrm{w2c}} \Sigma R_{\mathrm{w2c}}^\top J^\top \in \mathbb{R}^{2\times 2}$",
             ha="center", fontsize=9.2, color=SLATE,
             bbox=dict(boxstyle="round,pad=0.3", fc=AMBER_LIGHT, ec=AMBER, lw=1.0))

    # (b) Tile-Based Rasterization Pipeline
    ax2.set_title("(b) Tile-Based Differentiable Splat Rasterizer")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")

    steps = [
        (8.0, "1. Frustum Culling & Projection", r"Keep $z_c > z_{\mathrm{near}}$, compute $(\mu_{2D}, \Sigma_{2D})$ & SH color", BLUE_LIGHT, BLUE),
        (5.8, "2. 16x16 Screen Tile Assignment", "Duplicate Gaussian keys for each overlapped tile", PURPLE_LIGHT, PURPLE),
        (3.6, "3. Fast GPU Radix Sort (Tile ID, Depth)", "Sort splats front-to-back per tile in O(N)", AMBER_LIGHT, AMBER),
        (1.2, "4. Per-Pixel Alpha Blending (Early Exit)", r"$C = \Sigma\, c_i \alpha_i \Pi_{j<i}(1-\alpha_j)$, stop when $T_i < 10^{-4}$", GREEN_LIGHT, GREEN),
    ]
    for y, title, sub, fc, ec in steps:
        draw_box(ax2, 0.6, y, 8.8, 1.55, f"{title}\n{sub}", fc=fc, ec=ec, fontsize=8.8, radius=0.3)
    for y1, y2 in [(7.95, 7.4), (5.75, 5.2), (3.55, 2.8)]:
        draw_arrow(ax2, 5.0, y1, 5.0, y2, color=SLATE, lw=1.6)

    fig.tight_layout(pad=1.3)
    fig.savefig(OUT_DIR / "fig_l3dv_ch07_3dgs_splatting.png")
    plt.close(fig)


# =============================================================================
# Figure 7: Ch 09 — Multi-View Transformer [B, N, P, D] & LVSM/VGGT Flow
# =============================================================================
def make_ch09_multiview_transformer():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 4.0), gridspec_kw={"width_ratios": [1.0, 1.0, 1.35]})

    # (a) Frame-wise Attention Pattern (N=3 views, P=4 patches)
    N, P = 3, 4
    L = N * P
    M_frame = np.zeros((L, L))
    for i in range(N):
        M_frame[i*P:(i+1)*P, i*P:(i+1)*P] = 1.0

    ax1.set_title("(a) Frame-Wise Attention\n" + r"$O(N \cdot P^2)$ Within-View")
    ax1.imshow(M_frame, cmap="Blues", vmin=0, vmax=1.35)
    for k in range(1, N):
        ax1.axhline(k*P - 0.5, color=SLATE, lw=1.2)
        ax1.axvline(k*P - 0.5, color=SLATE, lw=1.2)
    ax1.set_xticks([1.5, 5.5, 9.5])
    ax1.set_xticklabels(["View 1", "View 2", "View 3"], fontsize=8.5)
    ax1.set_yticks([1.5, 5.5, 9.5])
    ax1.set_yticklabels(["View 1", "View 2", "View 3"], fontsize=8.5)
    ax1.set_xlabel("Key Tokens ($N \\times P$)")
    ax1.set_ylabel("Query Tokens")

    # (b) Global Cross-View Attention Pattern
    M_global = np.ones((L, L)) * 0.85
    for i in range(N):
        M_global[i*P:(i+1)*P, i*P:(i+1)*P] = 1.0
    ax2.set_title("(b) Global Cross-View Attention\n" + r"$O((N \cdot P)^2)$ All-to-All")
    ax2.imshow(M_global, cmap="Oranges", vmin=0, vmax=1.35)
    for k in range(1, N):
        ax2.axhline(k*P - 0.5, color=SLATE, lw=1.2)
        ax2.axvline(k*P - 0.5, color=SLATE, lw=1.2)
    ax2.set_xticks([1.5, 5.5, 9.5])
    ax2.set_xticklabels(["View 1", "View 2", "View 3"], fontsize=8.5)
    ax2.set_yticks([1.5, 5.5, 9.5])
    ax2.set_yticklabels(["View 1", "View 2", "View 3"], fontsize=8.5)
    ax2.set_xlabel("Key Tokens ($N \\times P$)")

    # (c) LVSM vs VGGT Dataflow
    ax3.set_title("(c) Feedforward Multi-View Architectures")
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.axis("off")

    # Top track: LVSM
    ax3.text(5.0, 9.25, "LVSM (Novel View Synthesis, Posed)", ha="center",
             fontsize=9.0, fontweight="bold", color=BLUE)
    draw_box(ax3, 0.2, 6.7, 2.7, 2.0, "Input Views +\nPlucker Rays\n" + r"$(\mathbf{d}, \mathbf{o}\times\mathbf{d})$",
             fc=BLUE_LIGHT, ec=BLUE, fontsize=8.1, radius=0.25)
    draw_box(ax3, 3.6, 6.7, 2.8, 2.0, "Multi-View\nTransformer\n(No 3D Grid)",
             fc=PURPLE_LIGHT, ec=PURPLE, fontsize=8.1, radius=0.25)
    draw_box(ax3, 7.1, 6.7, 2.7, 2.0, "Target Ray\nTokens ->\nNovel RGB",
             fc=GREEN_LIGHT, ec=GREEN, fontsize=8.1, radius=0.25)
    draw_arrow(ax3, 2.95, 7.7, 3.55, 7.7, color=SLATE, lw=1.4)
    draw_arrow(ax3, 6.45, 7.7, 7.05, 7.7, color=SLATE, lw=1.4)

    ax3.axhline(5.2, color="#cbd5e1", lw=1.0, ls="--")

    # Bottom track: VGGT / DUSt3R / pi^3
    ax3.text(5.0, 4.35, r"DUSt3R / VGGT / $\pi^3$ (3D Reconstruction, Unposed)", ha="center",
             fontsize=9.0, fontweight="bold", color=AMBER)
    draw_box(ax3, 0.2, 1.5, 2.7, 2.2, "Unposed RGB\nPatch Tokens\n" + r"$[B, N, P, D]$",
             fc=AMBER_LIGHT, ec=AMBER, fontsize=8.1, radius=0.25)
    draw_box(ax3, 3.6, 1.5, 2.8, 2.2, "Alternating\nFrame + Global\nAttention",
             fc=PURPLE_LIGHT, ec=PURPLE, fontsize=8.1, radius=0.25)
    draw_box(ax3, 7.1, 1.5, 2.7, 2.2, "3D Pointmaps\nDepth Maps\nCamera Poses",
             fc=RED_LIGHT, ec=RED, fontsize=8.1, radius=0.25)
    draw_arrow(ax3, 2.95, 2.6, 3.55, 2.6, color=SLATE, lw=1.4)
    draw_arrow(ax3, 6.45, 2.6, 7.05, 2.6, color=SLATE, lw=1.4)

    fig.tight_layout(pad=1.2)
    fig.savefig(OUT_DIR / "fig_l3dv_ch09_multiview_transformer.png")
    plt.close(fig)


# =============================================================================
# Figure 8: Ch 10 — Score Distillation Sampling (SDS) Optimization Loop
# =============================================================================
def make_ch10_sds_loop():
    fig, ax = plt.subplots(1, 1, figsize=(11.2, 4.5))
    ax.set_title("Score Distillation Sampling (SDS): Lifting a Frozen 2D Diffusion Prior to 3D")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # Forward path boxes
    draw_box(ax, 0.3, 3.3, 2.4, 1.9, "3D Parameters\n" + r"$\theta$ (NeRF / 3DGS)" + "\nOptimizable",
             fc=BLUE_LIGHT, ec=BLUE, fontsize=9.0, bold=False, radius=0.3)
    draw_box(ax, 3.3, 3.3, 2.5, 1.9, "Diff. Renderer\n" + r"$\mathbf{x} = g(\theta, c)$" + "\nRandom View $c$",
             fc=GREEN_LIGHT, ec=GREEN, fontsize=9.0, radius=0.3)
    draw_box(ax, 6.4, 3.3, 2.4, 1.9, "Add Noise $t$\n" + r"$\mathbf{z}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}$" + "\n" + r"$+\sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$",
             fc=AMBER_LIGHT, ec=AMBER, fontsize=8.8, radius=0.3)
    draw_box(ax, 9.4, 3.3, 2.6, 1.9, "Frozen 2D U-Net\n" + r"$\hat{\boldsymbol{\epsilon}}_\phi(\mathbf{z}_t; y, t)$" + "\n(Text Prompt $y$)",
             fc=PURPLE_LIGHT, ec=PURPLE, fontsize=8.9, radius=0.3)
    draw_box(ax, 12.6, 3.3, 2.1, 1.9, "Noise Residual\n" + r"$w(t)(\hat{\boldsymbol{\epsilon}}_\phi - \boldsymbol{\epsilon})$" + "\nStop-Grad",
             fc=RED_LIGHT, ec=RED, fontsize=8.8, radius=0.3)

    for x1, x2 in [(2.75, 3.25), (5.85, 6.35), (8.85, 9.35), (12.05, 12.55)]:
        draw_arrow(ax, x1, 4.25, x2, 4.25, color=SLATE, lw=1.7)

    # Backward gradient path bypassing U-Net Jacobian!
    # From Residual box down, left, bypassing Frozen U-Net, entering Renderer -> 3D params
    ax.plot([13.65, 13.65], [3.25, 1.35], color=RED, lw=2.0, ls="--")
    ax.plot([13.65, 4.55], [1.35, 1.35], color=RED, lw=2.0, ls="--")
    draw_arrow(ax, 4.55, 1.35, 4.55, 3.25, color=RED, lw=2.0, ls="--")
    draw_arrow(ax, 3.25, 3.7, 2.75, 3.7, color=RED, lw=2.0, ls="--")

    # Skip U-Net callout
    draw_box(ax, 7.6, 0.55, 5.2, 1.55,
             "Skip U-Net Jacobian (Score Estimator):\n"
             r"$\nabla_\theta \mathcal{L}_{\mathrm{SDS}} = \mathbb{E}_{t,\epsilon}\!\left[w(t)(\hat{\boldsymbol{\epsilon}}_\phi - \boldsymbol{\epsilon})\frac{\partial \mathbf{x}}{\partial \theta}\right]$",
             fc="#fff1f2", ec=RED, fontsize=9.0, radius=0.3)

    # Stop sign on U-Net backprop
    ax.text(10.7, 2.65, "X  No backprop through U-Net", ha="center",
            fontsize=8.6, color=RED, fontweight="bold")
    ax.text(1.5, 2.45, r"Update $\theta$", ha="center", fontsize=9.0, color=BLUE, fontweight="bold")

    fig.tight_layout(pad=1.2)
    fig.savefig(OUT_DIR / "fig_l3dv_ch10_sds_loop.png")
    plt.close(fig)


if __name__ == "__main__":
    make_ch01_projection_ambiguity()
    make_ch03_camera_coords()
    make_ch03_soft_rasterization()
    make_ch05_smpl_lbs()
    make_ch06_nerf_pipeline()
    make_ch07_3dgs_splatting()
    make_ch09_multiview_transformer()
    make_ch10_sds_loop()
    print("Successfully generated 8 figures in", OUT_DIR)
