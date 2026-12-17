import os, sys, json
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.colors import LinearSegmentedColormap, to_rgb

sys.path.insert(0, ".")
from models.thermoplug_v4 import ThermoPlugFSFinal
from datasets.rgbt_dataset import IMAGENET_MEAN, IMAGENET_STD

OUT_DIR = "./results/final_figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Refined Top-Journal Macaron Pastel Palette (print-calibrated contrast)
P = {
    "sky_1":   "#E1F1FB", "sky_2":   "#B3DAF3", "sky_e":   "#3B74A3",
    "mint_1":  "#DFF2DC", "mint_2":  "#B0DDB0", "mint_e":  "#3D7E48",
    "peach_1": "#FDE5CF", "peach_2": "#F4BC8B", "peach_e": "#B8662B",
    "teal_1":  "#D7F2EE", "teal_2":  "#9BD7D0", "teal_e":  "#247870",
    "lav_1":   "#ECE5FA", "lav_2":   "#CCBCEB", "lav_e":   "#634D99",
    "yell_1":  "#FFF3C9", "yell_2":  "#F9DA7D", "yell_e":  "#AD8114",
    "rose_1":  "#FCE0E9", "rose_2":  "#F2B1C5", "rose_e":  "#A34262",
    "ink":     "#15202B",
    "sub":     "#3E4C59",
    "wire":    "#24303C",
    "red_w":   "#C53030",
    "blue_w":  "#2563A6",
    "teal_w":  "#1B736B",
    "peach_w": "#BA6222",
    "lav_w":   "#614899",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def rbox(ax, x, y, w, h, fc, ec, lw=1.15, r=0.14, zorder=3, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.015,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    return p


def grad_rbox(ax, x, y, w, h, c_top, c_bot, ec, lw=1.15, r=0.14, zorder=3, horiz=False):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.015,rounding_size={r}",
                           facecolor="none", edgecolor=ec, linewidth=lw, zorder=zorder + 1)
    ax.add_patch(patch)
    n = 64
    arr = np.linspace(0, 1, n).reshape(1, n) if horiz else np.linspace(1, 0, n).reshape(n, 1)
    cmap = LinearSegmentedColormap.from_list("g", [c_bot, c_top])
    im = ax.imshow(arr, cmap=cmap, aspect="auto",
                   extent=[x - 0.03, x + w + 0.03, y - 0.03, y + h + 0.03],
                   origin="lower", zorder=zorder, interpolation="bicubic")
    im.set_clip_path(patch)
    return patch


def cuboid_3d(ax, x, y, w, h, dx=0.16, dy=0.14, c_front="#B3DAF3", ec="#3B74A3", lw=0.9, n_slices=3, zorder=4):
    rgb = np.array(to_rgb(c_front))
    c_top = np.clip(rgb * 1.08 + 0.04, 0, 1)
    c_side = np.clip(rgb * 0.85, 0, 1)
    ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, facecolor=c_top, edgecolor=ec, linewidth=lw, zorder=zorder))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, facecolor=c_side, edgecolor=ec, linewidth=lw, zorder=zorder))
    ax.add_patch(Rectangle((x, y), w, h, facecolor=c_front, edgecolor=ec, linewidth=lw, zorder=zorder + 0.2))
    if n_slices > 1:
        for k in range(1, n_slices):
            f = k / n_slices
            ax.plot([x + f * dx, x + f * dx + w], [y + h + f * dy, y + h + f * dy], color=ec, lw=0.55, alpha=0.6, zorder=zorder + 0.3)
            ax.plot([x + w + f * dx, x + w + f * dx], [y + f * dy, y + f * dy + h], color=ec, lw=0.55, alpha=0.6, zorder=zorder + 0.3)


def stacked_tensor_bars(ax, x, y, w, h, dx=0.14, dy=0.11, colors=None, ec="#475569", lw=0.7, zorder=4):
    if colors is None:
        colors = ["#D8E8F6", "#C8E6DC", "#D5ECCB", "#F6E9B2", "#FAD5B8"]
    sh = h / len(colors)
    for i, c in enumerate(colors):
        cuboid_3d(ax, x, y + i * sh, w, sh, dx=dx, dy=dy, c_front=c, ec=ec, lw=lw, n_slices=1, zorder=zorder + i * 0.05)


def ortho_wire(ax, pts, color="#24303C", lw=1.25, ls="-", arrow_end=True, zorder=4, hl=5.2, hw=3.0):
    pts = list(pts)
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=lw, ls=ls, solid_joinstyle="round", zorder=zorder)
    x1, y1 = pts[-2]
    x2, y2 = pts[-1]
    if arrow_end:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                     color=color, linewidth=lw, linestyle=ls,
                                     shrinkA=0, shrinkB=0, zorder=zorder + 0.1))
    else:
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls, zorder=zorder)


def op_node(ax, cx, cy, sym, r=0.20, fc="#FFFFFF", ec="#24303C", fsize=10.0, zorder=6):
    ax.add_patch(Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=zorder))
    ax.text(cx, cy, sym, ha="center", va="center", fontsize=fsize, fontweight="bold", color=P["ink"], zorder=zorder + 0.5)


def draw_kernel_grid(ax, x, y, size, vals, title, zorder=5):
    cell = size / 3.0
    cols = ("#C5E3F6", "#F1F8FD", "#7DBAE5")
    for r in range(3):
        for c in range(3):
            v = vals[r][c]
            fc = cols[2] if v > 0 else (cols[0] if v < 0 else cols[1])
            ax.add_patch(Rectangle((x + c * cell, y + (2 - r) * cell), cell, cell,
                                   facecolor=fc, edgecolor="#3B6E94", linewidth=0.65, zorder=zorder))
            ax.text(x + (c + 0.5) * cell, y + (2 - r + 0.5) * cell, str(v),
                    ha="center", va="center", fontsize=6.6, fontweight="bold", color=P["ink"], zorder=zorder + 0.2)
    ax.text(x + size / 2.0, y - 0.12, title, ha="center", va="top", fontsize=7.2, color=P["ink"], style="italic", zorder=zorder)


def add_zoom_overlay(img_rgb, cx, cy, box=60):
    out = img_rgb.copy()
    H, W = out.shape[:2]
    x0 = max(4, min(W - box - 4, cx - box // 2))
    y0 = max(4, min(H - box - 4, cy - box // 2))
    crop = cv2.resize(out[y0:y0 + box, x0:x0 + box], (108, 108), interpolation=cv2.INTER_LINEAR)
    cv2.rectangle(out, (x0, y0), (x0 + box, y0 + box), (225, 45, 45), 4)
    out[6:114, W - 114:W - 6] = crop
    cv2.rectangle(out, (W - 114, 6), (W - 6, 114), (225, 45, 45), 4)
    return out


def embed_img(ax, img_arr, x, y, zoom=0.14, cmap=None, border_color="#334155", lw=1.0, zorder=5):
    if cmap is not None:
        cm = plt.get_cmap(cmap)
        lo, hi = float(img_arr.min()), float(img_arr.max())
        if cmap == "coolwarm":
            vm = max(abs(lo), abs(hi), 1e-5)
            im_n = (np.clip(img_arr, -vm, vm) + vm) / (2 * vm)
        else:
            im_n = (img_arr - lo) / (hi - lo + 1e-6)
        img_rgb = (cm(im_n)[:, :, :3] * 255).astype(np.uint8)
    else:
        img_rgb = img_arr
    oi = OffsetImage(img_rgb, zoom=zoom)
    ab = AnnotationBbox(oi, (x, y), frameon=True, pad=0.03,
                        bboxprops=dict(edgecolor=border_color, linewidth=lw, facecolor="white"), zorder=zorder)
    ax.add_artist(ab)


@torch.no_grad()
def get_real_thumbnails():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sp = json.load(open("./splits/irt_pavement_splits.json"))
    best_it = sp["test"][15]
    for cand in sp["test"][:45]:
        if 0.045 < cand["fg_ratio"] < 0.11 and cand["mean_luma"] > 125:
            best_it = cand
            break
    rgb = cv2.resize(cv2.cvtColor(cv2.imread(best_it["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (256, 256))
    ir  = cv2.resize(cv2.cvtColor(cv2.imread(best_it["ir"],  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (256, 256))
    gt  = cv2.resize((cv2.imread(best_it["mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)

    s1 = "./checkpoints/stage1_rgb_public3/best_rgb_foundation.pth"
    cp = "./checkpoints/stage2_v4_final/thermoplug_v4_20shot_s0.pth"
    m = ThermoPlugFSFinal(rgb_foundation_ckpt=s1).to(device)
    m.load_state_dict(torch.load(cp, map_location="cpu", weights_only=False)["state_dict"], strict=False)
    m.eval()

    def norm_t(u8):
        im = cv2.resize(u8, (448, 448))
        x = (im.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)

    logits, aux = m(norm_t(rgb), norm_t(ir), return_aux=True)
    pred = (torch.sigmoid(logits)[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
    pred_256 = cv2.resize(pred, (256, 256), interpolation=cv2.INTER_NEAREST)

    ys, xs = np.where(gt[90:220, 30:180] > 0)
    cx = int(np.median(xs) + 30) if len(xs) > 0 else 110
    cy = int(np.median(ys) + 90) if len(ys) > 0 else 150

    rgb_z = add_zoom_overlay(rgb, cx, cy, box=60)
    ir_z  = add_zoom_overlay(ir, cx, cy, box=60)
    mask_vis = np.full((256, 256, 3), 24, dtype=np.uint8)
    mask_vis[pred_256 == 1] = [80, 224, 212]
    mask_z = add_zoom_overlay(mask_vis, cx, cy, box=60)

    grad = cv2.resize(aux["grad_rgb"][0, 0].cpu().numpy(), (256, 256))
    gate = cv2.resize(aux["rad_gates"][0][0, 0].cpu().numpy(), (256, 256))
    dlog = cv2.resize(aux["delta_logits"][0, 0].cpu().numpy(), (256, 256))
    return rgb_z, ir_z, mask_z, grad, gate, dlog


def draw_fig1_overall(rgb_z, ir_z, mask_z, grad):
    """Print-Matched Ultra-Clean Fig. 1 (14.4 x 8.6 in -> zero wire/text crossings, generous padding)."""
    fig, ax = plt.subplots(figsize=(14.4, 8.6))
    ax.set_xlim(0, 20.6)
    ax.set_ylim(0, 11.8)
    ax.axis("off")

    # Outer Main Frame
    rbox(ax, 0.15, 1.05, 20.30, 10.60, fc="#FFFFFF", ec="#2D3748", lw=1.35, r=0.18, zorder=1)
    ax.text(0.45, 11.30, "ThermoPlug-FS: Frozen RGB Foundation + 0.56M (2.0%) Zero-Initialized Thermal Plug-In",
            fontsize=11.4, fontweight="bold", color=P["ink"], va="center")

    # --- Left Input Column ---
    rbox(ax, 0.35, 1.30, 2.55, 9.62, fc="#F8FAFC", ec="#94A3B8", lw=0.95, ls="--", r=0.14, zorder=2)

    embed_img(ax, rgb_z, 1.62, 9.72, zoom=0.205, border_color=P["sky_e"])
    ax.text(1.62, 8.50, "Visible RGB $I_{\\mathrm{rgb}}$\n$448{\\times}448{\\times}3$", ha="center", va="top",
            fontsize=8.3, fontweight="bold", color=P["ink"])

    # Sobel/Laplacian Filter Box (enlarged kernel cells for crisp legibility)
    rbox(ax, 0.48, 5.10, 2.28, 2.44, fc="#EFF6FC", ec=P["sky_e"], lw=0.95, r=0.10, zorder=3)
    ax.text(1.62, 7.30, "RGB Gradient $\\Phi_{\\nabla}$", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#235789")
    draw_kernel_grid(ax, 0.62, 6.18, 0.78, [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], "$K_x$", zorder=5)
    draw_kernel_grid(ax, 1.84, 6.18, 0.78, [[0, 1, 0], [1, -4, 1], [0, 1, 0]], "$K_{\\mathrm{lap}}$", zorder=5)
    embed_img(ax, grad, 1.18, 5.48, zoom=0.075, cmap="magma", border_color="#6B46C1", lw=0.8)
    ax.text(2.12, 5.48, "$G_{\\mathrm{rgb}}$", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#5B3A8A")
    ortho_wire(ax, [(1.62, 7.90), (1.62, 7.56)], color=P["sky_e"], lw=1.15)

    embed_img(ax, ir_z, 1.62, 3.30, zoom=0.205, border_color=P["peach_e"])
    ax.text(1.62, 2.08, "Thermal IR $I_{\\mathrm{ir}}$\n($m_T{\\in}\\{0,1\\}$)", ha="center", va="top",
            fontsize=8.3, fontweight="bold", color=P["ink"])

    # --- Top Stream: Frozen Stage-1 RGB Encoder (MiT-B2) ---
    rbox(ax, 3.16, 7.58, 9.44, 3.34, fc="#F5FBF5", ec=P["mint_e"], lw=1.1, ls="--", r=0.14, zorder=2)
    ax.text(3.36, 10.66, "Stage 1: Frozen RGB Backbone (MiT-B2, 27.0M; 9,055 RGB)",
            ha="left", va="center", fontsize=8.5, fontweight="bold", color="#235E2D")
    rbox(ax, 11.14, 10.47, 1.26, 0.36, fc="#E1F0FB", ec=P["sky_e"], lw=0.9, r=0.08, zorder=4)
    ax.text(11.77, 10.65, "FROZEN", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1E4E79", zorder=5)

    stage_xs = [3.34, 5.64, 7.94, 10.24]
    rgb_specs = [
        ("S1", "64",  "1/4",  0.94, 0.16, 3),
        ("S2", "128", "1/8",  0.82, 0.19, 4),
        ("S3", "320", "1/16", 0.72, 0.22, 5),
        ("S4", "512", "1/32", 0.62, 0.25, 6),
    ]
    for i, (sx, (sname, ch, res, ch_h, ch_dx, nsl)) in enumerate(zip(stage_xs, rgb_specs)):
        grad_rbox(ax, sx, 8.94, 1.42, 1.04, P["mint_1"], P["mint_2"], P["mint_e"], lw=1.05, r=0.10, zorder=3)
        ax.text(sx + 0.71, 9.64, f"MiT-{sname}", ha="center", va="center", fontsize=8.6, fontweight="bold", color=P["ink"], zorder=5)
        ax.text(sx + 0.71, 9.22, f"{res} · C={ch}", ha="center", va="center", fontsize=7.5, color="#23532B", zorder=5)

        cy_base = 9.46 - ch_h / 2.0
        cuboid_3d(ax, sx + 1.72, cy_base, 0.28, ch_h, dx=ch_dx, dy=0.14, c_front=P["sky_2"], ec=P["sky_e"], lw=0.85, n_slices=nsl)
        # Place F_i cleanly ABOVE cuboid (zero wire collision!)
        ax.text(sx + 1.92, cy_base + ch_h + 0.20, f"$F_{i+1}$", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color="#1E4E79")

        grad_rbox(ax, sx, 7.76, 1.42, 0.72, P["lav_1"], P["lav_2"], P["lav_e"], lw=1.0, r=0.09, zorder=3)
        ax.text(sx + 0.71, 8.12, "Token Adapt.\n($r{=}16$, 0-Init)", ha="center", va="center",
                fontsize=7.2, fontweight="bold", color="#443072", zorder=5)

        op_node(ax, sx + 1.57, 9.46, "+", r=0.13, fc=P["lav_1"], ec=P["lav_e"], fsize=8.8)
        ortho_wire(ax, [(sx + 0.71, 8.92), (sx + 0.71, 8.50)], color=P["lav_w"], lw=1.05, hl=4.2, hw=2.5)
        ortho_wire(ax, [(sx + 1.44, 8.12), (sx + 1.57, 8.12), (sx + 1.57, 9.31)], color=P["lav_w"], lw=1.05, hl=4.2, hw=2.5)

        if i < 3:
            ortho_wire(ax, [(sx + 2.20, 9.46), (stage_xs[i + 1] - 0.02, 9.46)], color=P["red_w"], lw=1.25)

    ortho_wire(ax, [(2.48, 9.46), (3.32, 9.46)], color=P["wire"], lw=1.35)

    # --- Middle Row: 4-Scale ASDF ---
    rbox(ax, 3.16, 5.20, 9.44, 1.88, fc="#F2FAF9", ec=P["teal_e"], lw=1.05, ls="--", r=0.14, zorder=2)
    # Placed in wire-free top-left bay [3.34 .. 4.95], strictly left of MiT-S1 wire (x=5.20)
    ax.text(3.34, 6.84, "4-Scale ASDF", ha="left", va="center", fontsize=8.6, fontweight="bold", color="#1A5F59")

    for i, sx in enumerate(stage_xs):
        grad_rbox(ax, sx + 0.06, 5.40, 1.42, 0.92, P["teal_1"], P["teal_2"], P["teal_e"], lw=1.05, r=0.10, zorder=3)
        ax.text(sx + 0.77, 6.02, f"ASDF-{i+1}", ha="center", va="center", fontsize=8.6, fontweight="bold", color=P["ink"], zorder=5)
        ax.text(sx + 0.77, 5.62, "Zero-Init Gate", ha="center", va="center", fontsize=7.3, color="#19524D", zorder=5)

        fh = 0.68 - i * 0.06
        cuboid_3d(ax, sx + 1.66, 5.86 - fh / 2.0, 0.24, fh, dx=0.11, dy=0.10, c_front=P["teal_2"], ec=P["teal_e"], lw=0.8, n_slices=3)
        ax.text(sx + 1.82, 5.86 - fh / 2.0 - 0.08, f"$\\tilde{{F}}_{i+1}$", ha="center", va="top",
                fontsize=8.0, fontweight="bold", color="#1A5F59")

        # Drop from bottom of blue cuboid (x=sx+1.86) cleanly down to y=6.58 (below title), turn left into ASDF-i
        cy_bot = 9.46 - rgb_specs[i][3] / 2.0 - 0.02
        ortho_wire(ax, [(sx + 1.86, cy_bot), (sx + 1.86, 6.58), (sx + 0.77, 6.58), (sx + 0.77, 6.34)],
                   color=P["sky_e"], lw=1.05, ls="--", hl=4.4, hw=2.6)

    # RGB Gradient Bus (y=4.88) + label cleanly in wire-free bay [4.66 .. 6.72] at y=4.62
    ax.plot([2.78, 10.68], [4.88, 4.88], color="#6B46C1", lw=1.2, ls="-.", zorder=3)
    for sx in stage_xs:
        ortho_wire(ax, [(sx + 0.44, 4.88), (sx + 0.44, 5.38)], color="#6B46C1", lw=1.05, ls="-.", hl=4.0, hw=2.4)
    ax.text(5.65, 4.63, "RGB Gradient $G_{\\mathrm{rgb}}$", ha="center", va="center",
            fontsize=7.5, style="italic", fontweight="bold", color="#5B3A8A")
    ax.text(7.95, 4.63, "(Sharpens Blur)", ha="center", va="center",
            fontsize=7.4, style="italic", color="#5B3A8A")

    # --- Bottom Stream: GroupNorm Thermal Side Adapter ---
    rbox(ax, 3.16, 2.28, 9.44, 1.96, fc="#FFF9F4", ec=P["peach_e"], lw=1.1, ls="--", r=0.14, zorder=2)
    # Title & badge cleanly at BOTTOM of Stage-2 box (zero upward wires cross here!)
    ax.text(3.36, 2.52, "Stage 2: GroupNorm Thermal Side Adapter (5–20 Shot)",
            ha="left", va="center", fontsize=8.4, fontweight="bold", color="#944B16")
    rbox(ax, 10.74, 2.36, 1.66, 0.34, fc=P["peach_1"], ec=P["peach_e"], lw=0.9, r=0.08, zorder=4)
    ax.text(11.57, 2.53, "TRAINABLE 2%", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#8A4210", zorder=5)

    t_dims = [32, 48, 64, 96]
    for i, sx in enumerate(stage_xs):
        grad_rbox(ax, sx + 0.04, 2.94, 1.42, 0.94, P["peach_1"], P["peach_2"], P["peach_e"], lw=1.05, r=0.10, zorder=3)
        ax.text(sx + 0.75, 3.58, f"T-S{i+1} ({t_dims[i]})", ha="center", va="center", fontsize=8.4, fontweight="bold", color=P["ink"], zorder=5)
        ax.text(sx + 0.75, 3.18, "DSConv+GN", ha="center", va="center", fontsize=7.3, color="#8A4210", zorder=5)

        th = 0.68 - i * 0.06
        cuboid_3d(ax, sx + 1.66, 3.41 - th / 2.0, 0.24, th, dx=0.10, dy=0.09, c_front=P["peach_2"], ec=P["peach_e"], lw=0.8, n_slices=2)
        ax.text(sx + 1.80, 3.41 - th / 2.0 - 0.07, f"$T_{i+1}$", ha="center", va="top",
                fontsize=8.2, fontweight="bold", color="#944B16")

        # Upward thermal wire: cuboid top -> y=4.42 -> left to sx+1.16 -> up into ASDF-i bottom
        ortho_wire(ax, [(sx + 1.78, 3.41 + th / 2.0 + 0.10), (sx + 1.78, 4.42), (sx + 1.16, 4.42), (sx + 1.16, 5.38)],
                   color=P["peach_w"], lw=1.15, hl=4.4, hw=2.6)
        if i < 3:
            ortho_wire(ax, [(sx + 2.02, 3.41), (stage_xs[i + 1] + 0.02, 3.41)], color=P["peach_w"], lw=1.15)

    ortho_wire(ax, [(2.48, 3.41), (3.18, 3.41)], color=P["peach_w"], lw=1.35)

    # --- Right Column: Frozen FPN Decoder + CMDC + HR Refiner + Mask ---
    rbox(ax, 13.30, 5.20, 3.34, 5.72, fc="#F4F9FE", ec=P["sky_e"], lw=1.1, ls="--", r=0.14, zorder=2)
    ax.text(14.97, 10.48, "Frozen FPN Decoder\n+ Zero-Init CMDC", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#1E4E79")

    dec_ys = [5.48, 6.60, 7.72, 8.84]
    dec_tags = ["P4 (192)", "P3 (192)", "P2 (192)", "P1 (192)"]
    for i, (dy, tag) in enumerate(zip(dec_ys, dec_tags)):
        grad_rbox(ax, 13.48, dy, 1.42, 0.76, P["sky_1"], P["sky_2"], P["sky_e"], lw=1.0, r=0.09, zorder=3)
        ax.text(14.19, dy + 0.38, tag, ha="center", va="center", fontsize=8.2, fontweight="bold", color=P["ink"], zorder=5)
        grad_rbox(ax, 15.26, dy + 0.04, 1.20, 0.68, P["yell_1"], P["yell_2"], P["yell_e"], lw=0.95, r=0.08, zorder=3)
        ax.text(15.86, dy + 0.38, f"CMDC-{4-i}\n(0-Init)", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#755508", zorder=5)
        op_node(ax, 15.08, dy + 0.38, "+", r=0.12, fc="#FFFFFF", ec=P["yell_e"], fsize=8.6)
        if i < 3:
            ortho_wire(ax, [(14.19, dy + 0.78), (14.19, dec_ys[i + 1] - 0.02)], color=P["blue_w"], lw=1.15)

    # Clean wide gutter between ASDF (12.60) and FPN (13.30) -> {F̃_l} sits in pure whitespace!
    ortho_wire(ax, [(12.26, 5.86), (13.46, 5.86)], color=P["teal_w"], lw=1.4)
    ax.text(12.95, 6.26, "$\\{\\tilde{F}_l\\}$", ha="center", va="center", fontsize=8.8, fontweight="bold", color=P["teal_w"])

    # HR Refiner + Output Mask
    grad_rbox(ax, 16.96, 8.28, 3.28, 1.66, P["rose_1"], P["rose_2"], P["rose_e"], lw=1.15, r=0.12, zorder=3)
    ax.text(18.60, 9.56, "HR Boundary Refiner ($H/2$)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=P["ink"], zorder=5)
    ax.text(18.60, 9.08, "2×DSConv + GN + 0-Init $\\Psi_\\Delta$", ha="center", va="center", fontsize=7.6, color="#7A2843", zorder=5)
    ax.text(18.60, 8.58, "$Z = Z_{\\mathrm{base}} + m_T\\Delta Z$", ha="center", va="center", fontsize=8.2, fontweight="bold", color=P["ink"], zorder=5)
    ortho_wire(ax, [(16.48, 9.22), (16.94, 9.22)], color=P["blue_w"], lw=1.3)

    embed_img(ax, mask_z, 18.60, 6.46, zoom=0.205, border_color=P["rose_e"])
    ax.text(18.60, 5.26, "Crack Mask $\\hat{M}$ (47.2 FPS)", ha="center", va="top", fontsize=8.3, fontweight="bold", color=P["ink"])
    ortho_wire(ax, [(18.60, 8.26), (18.60, 7.42)], color=P["wire"], lw=1.35)

    # Training-Only Supervision Card
    rbox(ax, 13.30, 2.28, 6.94, 2.28, fc="#FFFDF2", ec=P["yell_e"], lw=1.05, ls="--", r=0.12, zorder=2)
    ax.text(16.77, 4.26, "Training-Only Supervision (0 Inference Cost)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#7A5A08")
    grad_rbox(ax, 13.52, 2.50, 2.04, 1.42, P["yell_1"], P["yell_2"], P["yell_e"], lw=0.95, r=0.09, zorder=3)
    ax.text(14.54, 3.21, "Modality\nDropout\n$\\mathcal{L}_{\\mathrm{seg}}{+}0.6\\mathcal{L}_{\\mathrm{deg}}$", ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=5)
    grad_rbox(ax, 15.75, 2.50, 2.04, 1.42, P["lav_1"], P["lav_2"], P["lav_e"], lw=0.95, r=0.09, zorder=3)
    ax.text(16.77, 3.21, "Frozen Proto.\nAlignment\n$0.2\\,\\mathcal{L}_{\\mathrm{proto}}$", ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=5)
    grad_rbox(ax, 17.98, 2.50, 2.04, 1.42, P["peach_1"], P["peach_2"], P["peach_e"], lw=0.95, r=0.09, zorder=3)
    ax.text(19.00, 3.21, "Thermal\nAux Head\n$0.15\\,\\mathcal{L}_{\\mathrm{aux}}^{T}$", ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=5)
    ortho_wire(ax, [(18.60, 4.88), (18.60, 4.58)], color=P["yell_e"], lw=1.15, ls="--")

    # Zero-Forgetting Theorem Banner
    grad_rbox(ax, 3.16, 1.30, 17.08, 0.72, "#FFF5F5", "#FDE2E2", "#C53030", lw=1.05, r=0.10, zorder=3, horiz=True)
    ax.text(11.70, 1.66,
            "Zero-Forgetting ($m_T{=}0$): Exact Frozen RGB Foundation ($\\Delta$mIoU = 0.00%, 72.6 FPS)   |   Trainable Plug-In: 0.56M (2.0%)",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#991B1B", zorder=5)

    # Bottom Unified Legend Bar
    rbox(ax, 0.15, 0.12, 20.30, 0.74, fc="#FAFBFD", ec="#64748B", lw=0.95, r=0.12, zorder=2)
    leg_blocks = [
        (0.42, P["mint_2"],  P["mint_e"],  "Frozen MiT-B2"),
        (3.10, P["lav_2"],   P["lav_e"],   "Token Adapter"),
        (5.80, P["peach_2"], P["peach_e"], "Thermal Adapter"),
        (8.80, P["teal_2"],  P["teal_e"],  "ASDF Fusion"),
        (11.40,P["sky_2"],   P["sky_e"],   "Frozen FPN"),
        (13.80,P["yell_2"],  P["yell_e"],  "CMDC / Loss"),
        (16.35,P["rose_2"],  P["rose_e"],  "HR Refiner"),
    ]
    for lx, fc, ec, lb in leg_blocks:
        rbox(ax, lx, 0.36, 0.38, 0.26, fc=fc, ec=ec, lw=0.9, r=0.05, zorder=4)
        ax.text(lx + 0.48, 0.49, lb, ha="left", va="center", fontsize=8.1, fontweight="bold", color=P["ink"])
    cuboid_3d(ax, 18.55, 0.36, 0.18, 0.24, dx=0.08, dy=0.06, c_front=P["sky_2"], ec=P["sky_e"], lw=0.75, n_slices=2)
    ax.text(18.92, 0.49, "3D Tensor", ha="left", va="center", fontsize=8.1, fontweight="bold", color=P["ink"])

    fig.savefig(f"{OUT_DIR}/Fig1_Overall_Architecture.png")
    fig.savefig(f"{OUT_DIR}/Fig1_Overall_Architecture.pdf")
    plt.close(fig)
    print("Saved print-crisp Fig1_Overall_Architecture")


def draw_fig2_modules(grad, gate, dlog):
    """Print-Matched Crisp Fig. 2 (13.8 x 8.8 in -> bold legible fonts with zero overflow!)."""
    fig, ax = plt.subplots(figsize=(13.8, 8.8))
    ax.set_xlim(0, 19.6)
    ax.set_ylim(0, 12.6)
    ax.axis("off")

    # =========================================================================
    # PANEL (a): Top-Left — ASDF
    # =========================================================================
    rbox(ax, 0.18, 6.50, 10.95, 5.92, fc="#FFFFFF", ec="#2D3748", lw=1.25, r=0.16, zorder=1)
    ax.text(0.45, 12.12, "(a) Asymmetric De-artifacting Fusion (ASDF)",
            ha="left", va="center", fontsize=10.2, fontweight="bold", color=P["ink"])

    stacked_tensor_bars(ax, 0.48, 9.95, 0.40, 0.96, dx=0.13, dy=0.10,
                        colors=["#D9EEF9", "#C5E3F6", "#B3D9F2", "#C9E8D2"], ec=P["sky_e"], lw=0.7)
    ax.text(0.74, 9.78, "RGB $F_l$", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#1E4E79")

    stacked_tensor_bars(ax, 0.54, 8.15, 0.40, 0.86, dx=0.13, dy=0.10,
                        colors=["#FCE6D2", "#FAD4B2", "#F5BF90", "#F0AE74"], ec=P["peach_e"], lw=0.7)
    ax.text(0.84, 7.98, "Thermal $T_l$", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#944B16")

    embed_img(ax, grad, 0.78, 7.16, zoom=0.105, cmap="magma", border_color="#6B46C1")
    ax.text(0.78, 6.66, "Grad $G_l$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#5B3A8A")

    # Top Identity Skip
    ortho_wire(ax, [(0.70, 11.04), (0.70, 11.56), (10.48, 11.56), (10.48, 9.64)], color=P["mint_e"], lw=1.3)
    ax.text(5.60, 11.72, "Identity Skip $F_l$  (Zero-Init: $\\gamma_l{=}0, \\beta_l{=}0 \\Rightarrow \\tilde{F}_l \\equiv F_l$ at Step 0 & $m_T{=}0$)",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="#235E2D")

    # RGB Low-rank & Thermal Sharpen
    grad_rbox(ax, 1.75, 10.08, 1.76, 0.78, P["sky_1"], P["sky_2"], P["sky_e"], lw=1.0, r=0.10, zorder=3)
    ax.text(2.63, 10.47, "1×1 PWC + GN\n$R_{\\mathrm{low}}$ ($r{=}32$)", ha="center", va="center", fontsize=7.7, fontweight="bold", zorder=5)
    ortho_wire(ax, [(1.04, 10.47), (1.73, 10.47)], color=P["sky_e"], lw=1.1)

    op_node(ax, 1.92, 8.32, "C", r=0.19, fc="#FFFFFF", ec=P["teal_e"], fsize=9.0)
    ortho_wire(ax, [(1.04, 8.58), (1.48, 8.58), (1.48, 8.32), (1.72, 8.32)], color=P["peach_w"], lw=1.1)
    ortho_wire(ax, [(1.24, 7.16), (1.92, 7.16), (1.92, 8.11)], color="#6B46C1", lw=1.1)

    grad_rbox(ax, 2.42, 7.92, 1.92, 0.82, P["teal_1"], P["teal_2"], P["teal_e"], lw=1.0, r=0.10, zorder=3)
    ax.text(3.38, 8.33, "RGB→T Sharpen\n3×3 DSConv ($T_{\\mathrm{sh}}$)", ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=5)
    ortho_wire(ax, [(2.12, 8.32), (2.40, 8.32)], color=P["teal_w"], lw=1.1)

    # Conflict Gate Box
    rbox(ax, 4.56, 7.65, 2.86, 3.42, fc="#FFFDF2", ec=P["yell_e"], lw=1.0, ls="--", r=0.12, zorder=2)
    ax.text(5.99, 10.84, "Radiometric Conflict Gate", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#7A5A08")

    op_node(ax, 5.18, 9.65, "⊖", r=0.18, fc=P["rose_1"], ec=P["rose_e"], fsize=9.5)
    ax.text(5.78, 10.12, "$|T_{\\mathrm{sh}}{-}R_{\\mathrm{low}}|$", ha="center", va="center", fontsize=7.2, fontweight="bold", color=P["ink"])
    op_node(ax, 5.90, 9.65, "C", r=0.18, fc="#FFFFFF", ec=P["yell_e"], fsize=8.6)
    grad_rbox(ax, 6.32, 9.25, 0.86, 0.80, P["yell_1"], P["yell_2"], P["yell_e"], lw=0.95, r=0.09, zorder=3)
    ax.text(6.75, 9.65, "Conv\n+ $\\sigma$", ha="center", va="center", fontsize=7.8, fontweight="bold", zorder=5)

    ortho_wire(ax, [(3.53, 10.47), (5.18, 10.47), (5.18, 9.85)], color=P["sky_e"], lw=1.05)
    ortho_wire(ax, [(4.36, 8.33), (5.18, 8.33), (5.18, 9.45)], color=P["teal_w"], lw=1.05)
    ortho_wire(ax, [(5.37, 9.65), (5.71, 9.65)], color=P["wire"], lw=1.05)
    ortho_wire(ax, [(6.09, 9.65), (6.30, 9.65)], color=P["wire"], lw=1.05)

    embed_img(ax, gate, 6.01, 8.36, zoom=0.10, cmap="viridis", border_color=P["teal_e"])
    ax.text(6.01, 7.12, "Gate $g_{\\mathrm{rad}} \\in (0,1)$", ha="center", va="center", fontsize=7.9, fontweight="bold", color=P["teal_w"])
    ortho_wire(ax, [(6.75, 9.23), (6.75, 8.36), (6.46, 8.36)], color=P["teal_w"], lw=1.0, ls="--")

    # Dual Asymmetric Residuals
    grad_rbox(ax, 7.72, 9.82, 2.22, 1.10, P["rose_1"], P["rose_2"], P["rose_e"], lw=1.05, r=0.11, zorder=3)
    ax.text(8.83, 10.58, "Artifact Suppress", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#7F2441", zorder=5)
    ax.text(8.83, 10.12, "$-\\beta_l(1{-}g_{\\mathrm{rad}})\\odot R_{\\mathrm{sup}}$", ha="center", va="center", fontsize=7.4, color=P["ink"], zorder=5)

    grad_rbox(ax, 7.72, 7.82, 2.22, 1.10, P["sky_1"], P["teal_2"], P["teal_e"], lw=1.05, r=0.11, zorder=3)
    ax.text(8.83, 8.58, "Thermal Rescue", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1A5863", zorder=5)
    ax.text(8.83, 8.12, "$+\\gamma_l\\,g_{\\mathrm{rad}}\\odot T_{\\mathrm{up}}$", ha="center", va="center", fontsize=7.4, color=P["ink"], zorder=5)

    ortho_wire(ax, [(7.20, 9.65), (7.50, 9.65), (7.50, 10.37), (7.70, 10.37)], color=P["rose_e"], lw=1.15)
    ortho_wire(ax, [(7.50, 9.65), (7.50, 8.37), (7.70, 8.37)], color=P["teal_e"], lw=1.15)

    op_node(ax, 10.48, 9.40, "+", r=0.22, fc=P["lav_1"], ec=P["lav_e"], fsize=11.0)
    ortho_wire(ax, [(9.96, 10.37), (10.18, 10.37), (10.18, 9.52), (10.25, 9.52)], color=P["rose_e"], lw=1.15)
    ortho_wire(ax, [(9.96, 8.37), (10.18, 8.37), (10.18, 9.28), (10.25, 9.28)], color=P["teal_e"], lw=1.15)
    ax.text(10.48, 8.70, "$\\tilde{F}_l$", ha="center", va="top", fontsize=9.8, fontweight="bold", color=P["ink"])
    ortho_wire(ax, [(10.48, 9.16), (10.48, 8.80)], color=P["wire"], lw=1.2)

    # =========================================================================
    # PANEL (b): Top-Right — Token Adapter & CMDC
    # =========================================================================
    rbox(ax, 11.40, 6.50, 8.02, 5.92, fc="#FFFFFF", ec="#2D3748", lw=1.25, r=0.16, zorder=1)
    ax.text(11.65, 12.12, "(b) Zero-Init Calibration (Token Adapter & CMDC)",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color=P["ink"])

    # Token Adapter sub-box
    rbox(ax, 11.65, 9.48, 7.52, 2.30, fc="#FAF8FE", ec=P["lav_e"], lw=1.0, ls="--", r=0.12, zorder=2)
    ax.text(11.86, 11.54, "Parallel Token Adapter per Block (0.13M, $r_e{=}16$)",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color="#503A82")

    cuboid_3d(ax, 11.84, 10.24, 0.30, 0.66, dx=0.10, dy=0.08, c_front=P["sky_2"], ec=P["sky_e"], lw=0.8, n_slices=3)
    ax.text(12.02, 10.08, "$x$", ha="center", va="top", fontsize=8.6, fontweight="bold")

    grad_rbox(ax, 12.56, 10.30, 1.62, 0.78, P["mint_1"], P["mint_2"], P["mint_e"], lw=1.0, r=0.09, zorder=3)
    ax.text(13.37, 10.69, "Frozen Block\n$\\mathrm{Blk}_{s,b}(x)$", ha="center", va="center", fontsize=7.8, fontweight="bold", zorder=5)

    grad_rbox(ax, 14.56, 9.68, 1.38, 0.68, P["lav_1"], P["lav_2"], P["lav_e"], lw=0.95, r=0.08, zorder=3)
    ax.text(15.25, 10.02, "$W_{\\mathrm{down}}$ ($r{=}16$)\n+ GELU", ha="center", va="center", fontsize=7.3, fontweight="bold", zorder=5)

    grad_rbox(ax, 16.24, 9.68, 1.44, 0.68, P["rose_1"], P["rose_2"], P["rose_e"], lw=0.95, r=0.08, zorder=3)
    ax.text(16.96, 10.02, "$W_{\\mathrm{up}}$ (0-Init)\n$\\times m_T$", ha="center", va="center", fontsize=7.4, fontweight="bold", zorder=5)

    op_node(ax, 18.10, 10.69, "+", r=0.18, fc=P["lav_1"], ec=P["lav_e"], fsize=10.0)
    cuboid_3d(ax, 18.54, 10.34, 0.30, 0.66, dx=0.10, dy=0.08, c_front=P["lav_2"], ec=P["lav_e"], lw=0.8, n_slices=3)
    ax.text(18.74, 10.16, "$x'$", ha="center", va="top", fontsize=8.8, fontweight="bold")

    ortho_wire(ax, [(12.26, 10.69), (12.54, 10.69)], color=P["wire"], lw=1.1)
    ortho_wire(ax, [(14.20, 10.69), (17.90, 10.69)], color=P["mint_e"], lw=1.15)
    ortho_wire(ax, [(12.36, 10.69), (12.36, 10.02), (14.54, 10.02)], color=P["lav_w"], lw=1.1)
    ortho_wire(ax, [(15.96, 10.02), (16.22, 10.02)], color=P["lav_w"], lw=1.1)
    ortho_wire(ax, [(17.70, 10.02), (18.10, 10.02), (18.10, 10.49)], color=P["rose_e"], lw=1.1)
    ortho_wire(ax, [(18.30, 10.69), (18.52, 10.69)], color=P["wire"], lw=1.1)

    # CMDC sub-box
    rbox(ax, 11.65, 6.76, 7.52, 2.46, fc="#F5FAFE", ec=P["sky_e"], lw=1.0, ls="--", r=0.12, zorder=2)
    ax.text(11.86, 8.98, "Cross-Modal Decoder Calibration (CMDC, $l \\in \\{1..4\\}$)",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color="#1E4E79")

    grad_rbox(ax, 11.86, 8.06, 1.18, 0.60, P["sky_1"], P["sky_2"], P["sky_e"], lw=0.95, r=0.08, zorder=3)
    ax.text(12.45, 8.36, "FPN $P_l$", ha="center", va="center", fontsize=7.9, fontweight="bold", zorder=5)

    grad_rbox(ax, 11.86, 7.08, 1.18, 0.60, P["teal_1"], P["teal_2"], P["teal_e"], lw=0.95, r=0.08, zorder=3)
    ax.text(12.45, 7.38, "$\\mathrm{Up}(T_{\\mathrm{sh},l})$", ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=5)

    op_node(ax, 13.42, 7.38, "C", r=0.17, fc="#FFFFFF", ec=P["sky_e"], fsize=8.6)
    grad_rbox(ax, 13.80, 7.02, 2.24, 0.72, P["yell_1"], P["yell_2"], P["yell_e"], lw=0.95, r=0.09, zorder=3)
    ax.text(14.92, 7.38, "1×1 → 3×3 DW → 1×1\n(GN + GELU, mid=64)", ha="center", va="center", fontsize=6.7, fontweight="bold", zorder=5)

    grad_rbox(ax, 16.28, 7.06, 1.40, 0.64, P["rose_1"], P["rose_2"], P["rose_e"], lw=0.95, r=0.08, zorder=3)
    ax.text(16.98, 7.38, "$\\times\\eta_l$ (0-Init)\n$\\times m_T$", ha="center", va="center", fontsize=7.4, fontweight="bold", zorder=5)

    op_node(ax, 18.10, 8.36, "+", r=0.18, fc=P["lav_1"], ec=P["lav_e"], fsize=10.0)
    ax.text(18.74, 8.36, "$\\tilde{P}_l$", ha="center", va="center", fontsize=9.6, fontweight="bold")

    ortho_wire(ax, [(13.06, 8.36), (17.90, 8.36)], color=P["sky_e"], lw=1.15)
    ortho_wire(ax, [(13.42, 8.36), (13.42, 7.57)], color=P["sky_e"], lw=1.05)
    ortho_wire(ax, [(13.06, 7.38), (13.23, 7.38)], color=P["teal_w"], lw=1.1)
    ortho_wire(ax, [(13.61, 7.38), (13.78, 7.38)], color=P["wire"], lw=1.1)
    ortho_wire(ax, [(16.06, 7.38), (16.26, 7.38)], color=P["wire"], lw=1.1)
    ortho_wire(ax, [(17.70, 7.38), (18.10, 7.38), (18.10, 8.16)], color=P["rose_e"], lw=1.1)
    ortho_wire(ax, [(18.30, 8.36), (18.54, 8.36)], color=P["wire"], lw=1.15)

    # =========================================================================
    # PANEL (c): Bottom-Left — HR Boundary Refiner
    # =========================================================================
    rbox(ax, 0.18, 1.15, 9.35, 5.05, fc="#FFFFFF", ec="#2D3748", lw=1.25, r=0.16, zorder=1)
    ax.text(0.45, 5.90, "(c) High-Resolution Boundary Refiner ($H/2$, Zero-Init $\\Psi_\\Delta$)",
            ha="left", va="center", fontsize=9.6, fontweight="bold", color=P["ink"])

    in_hr = [
        (4.80, P["sky_1"],  P["sky_2"],  P["sky_e"],  "Frozen $D_{H/2}$"),
        (3.62, P["teal_1"], P["teal_2"], P["teal_e"], "$\\mathrm{Up}(T_{\\mathrm{sh},1})$"),
        (2.44, P["lav_1"],  P["lav_2"],  P["lav_e"],  "RGB Grad $G_{H/2}$"),
    ]
    for iy, c1, c2, ec, lb in in_hr:
        grad_rbox(ax, 0.45, iy, 1.72, 0.66, c1, c2, ec, lw=0.95, r=0.09, zorder=3)
        ax.text(1.31, iy + 0.33, lb, ha="center", va="center", fontsize=7.8, fontweight="bold", zorder=5)

    op_node(ax, 2.62, 3.95, "C", r=0.19, fc="#FFFFFF", ec=P["wire"], fsize=9.0)
    ortho_wire(ax, [(2.19, 5.13), (2.62, 5.13), (2.62, 4.16)], color=P["sky_e"], lw=1.1)
    ortho_wire(ax, [(2.19, 3.95), (2.41, 3.95)], color=P["teal_w"], lw=1.1)
    ortho_wire(ax, [(2.19, 2.77), (2.62, 2.77), (2.62, 3.74)], color=P["lav_w"], lw=1.1)

    grad_rbox(ax, 3.12, 3.55, 1.54, 0.80, P["mint_1"], P["mint_2"], P["mint_e"], lw=1.0, r=0.09, zorder=3)
    ax.text(3.89, 3.95, "2×DSConv 3×3\n+ GN + GELU", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=5)
    ortho_wire(ax, [(2.83, 3.95), (3.10, 3.95)], color=P["wire"], lw=1.1)

    grad_rbox(ax, 4.94, 3.55, 1.38, 0.80, P["rose_1"], P["rose_2"], P["rose_e"], lw=1.0, r=0.09, zorder=3)
    ax.text(5.63, 3.95, "1×1 $\\Psi_\\Delta$\n(0-Init) $\\times m_T$", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=5)
    ortho_wire(ax, [(4.68, 3.95), (4.92, 3.95)], color=P["wire"], lw=1.1)

    embed_img(ax, dlog, 7.22, 3.95, zoom=0.125, cmap="coolwarm", border_color=P["rose_e"])
    ax.text(7.22, 2.78, "Residual $\\Delta Z$\n(Blue: Suppress | Red: Rescue)", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#7A2843")
    ortho_wire(ax, [(6.34, 3.95), (6.64, 3.95)], color=P["rose_e"], lw=1.15)

    grad_rbox(ax, 6.46, 5.02, 1.52, 0.58, P["sky_1"], P["sky_2"], P["sky_e"], lw=0.95, r=0.08, zorder=3)
    ax.text(7.22, 5.31, "Frozen $Z_{\\mathrm{base}}$", ha="center", va="center", fontsize=7.9, fontweight="bold", zorder=5)

    op_node(ax, 8.56, 4.62, "+", r=0.20, fc=P["lav_1"], ec=P["lav_e"], fsize=10.5)
    ortho_wire(ax, [(8.00, 5.31), (8.56, 5.31), (8.56, 4.84)], color=P["sky_e"], lw=1.15)
    ortho_wire(ax, [(7.82, 3.95), (8.56, 3.95), (8.56, 4.40)], color=P["rose_e"], lw=1.15)
    ax.text(9.16, 4.62, "$Z$", ha="center", va="center", fontsize=10.5, fontweight="bold")
    ortho_wire(ax, [(8.78, 4.62), (8.98, 4.62)], color=P["wire"], lw=1.2)

    rbox(ax, 0.45, 1.38, 8.80, 0.66, fc="#FDF4F7", ec=P["rose_e"], lw=0.9, r=0.10, zorder=2)
    ax.text(4.85, 1.71, "Refines 1–3 px hairline boundaries while guaranteeing $Z \\equiv Z_{\\mathrm{base}}$ when $m_T{=}0$.",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#6B213A")

    # =========================================================================
    # PANEL (d): Bottom-Right — Anti-Modality-Laziness Training
    # =========================================================================
    rbox(ax, 9.78, 1.15, 9.64, 5.05, fc="#FFFFFF", ec="#2D3748", lw=1.25, r=0.16, zorder=1)
    ax.text(10.05, 5.90, "(d) Anti-Modality-Laziness Training (0 Inference Cost)",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color=P["ink"])

    # Dual-View Dropout
    rbox(ax, 10.05, 3.68, 9.10, 1.92, fc="#FFFDF2", ec=P["yell_e"], lw=1.0, ls="--", r=0.12, zorder=2)
    ax.text(10.25, 5.36, "1. Dual-View Degradation-Induced Modality Dropout", ha="left", va="center", fontsize=8.0, fontweight="bold", color="#7A5A08")

    grad_rbox(ax, 10.25, 4.54, 2.22, 0.58, P["mint_1"], P["mint_2"], P["mint_e"], lw=0.9, r=0.08, zorder=3)
    ax.text(11.36, 4.83, "View 1: Clean $(I_{\\mathrm{rgb}}, I_{\\mathrm{ir}})$", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=5)
    grad_rbox(ax, 10.25, 3.84, 2.22, 0.58, P["peach_1"], P["peach_2"], P["peach_e"], lw=0.9, r=0.08, zorder=3)
    ax.text(11.36, 4.13, "View 2: $(I_{\\mathrm{rgb}}^{\\mathrm{deg}}, I_{\\mathrm{ir}})$", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=5)

    rbox(ax, 12.82, 3.84, 2.86, 0.58, fc="#FFF4E5", ec=P["peach_e"], lw=0.85, r=0.08, zorder=3)
    ax.text(14.25, 4.13, "25% RGB=0 | 75% Dark/Oil", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#8A4210", zorder=5)
    ortho_wire(ax, [(12.49, 4.13), (12.80, 4.13)], color=P["peach_w"], lw=1.05)

    grad_rbox(ax, 16.08, 3.92, 2.86, 1.16, P["yell_1"], P["yell_2"], P["yell_e"], lw=1.0, r=0.10, zorder=3)
    ax.text(17.51, 4.72, "Shared Plug-In Forward", ha="center", va="center", fontsize=7.8, fontweight="bold", zorder=5)
    ax.text(17.51, 4.24, "$\\mathcal{L}_{\\mathrm{seg}}(Z_{\\mathrm{clean}}) + 0.6\\,\\mathcal{L}_{\\mathrm{seg}}(Z_{\\mathrm{deg}})$",
            ha="center", va="center", fontsize=7.4, zorder=5)
    ortho_wire(ax, [(12.49, 4.83), (16.06, 4.83)], color=P["mint_e"], lw=1.1)
    ortho_wire(ax, [(15.70, 4.13), (16.06, 4.13)], color=P["peach_w"], lw=1.1)

    # Frozen-Prototype Alignment
    rbox(ax, 10.05, 1.38, 9.10, 2.08, fc="#F8F5FE", ec=P["lav_e"], lw=1.0, ls="--", r=0.12, zorder=2)
    ax.text(10.25, 3.24, "2. Frozen-Prototype Manifold Alignment (Step-0 Full Gradient)", ha="left", va="center", fontsize=8.0, fontweight="bold", color="#503A82")

    grad_rbox(ax, 10.25, 2.38, 2.08, 0.56, P["sky_1"], P["sky_2"], P["sky_e"], lw=0.9, r=0.08, zorder=3)
    ax.text(11.29, 2.66, "Frozen $D_{\\mathrm{rgb}}$ (no-grad)", ha="center", va="center", fontsize=7.3, fontweight="bold", zorder=5)
    grad_rbox(ax, 10.25, 1.60, 2.08, 0.56, P["peach_1"], P["peach_2"], P["peach_e"], lw=0.9, r=0.08, zorder=3)
    ax.text(11.29, 1.88, "Thermal $E_T \\rightarrow \\Psi_{\\mathrm{aux}}$", ha="center", va="center", fontsize=7.3, fontweight="bold", zorder=5)

    rbox(ax, 12.74, 1.54, 3.44, 1.50, fc="#FFFFFF", ec=P["lav_e"], lw=0.9, r=0.12, zorder=3)
    ax.add_patch(Circle((13.66, 2.34), 0.50, facecolor="#E6F4EA", edgecolor=P["mint_e"], lw=0.9, ls=":", zorder=4))
    ax.add_patch(Circle((15.26, 2.34), 0.50, facecolor="#FDECEC", edgecolor=P["rose_e"], lw=0.9, ls=":", zorder=4))
    op_node(ax, 13.42, 2.52, "$p_R^+$", r=0.18, fc=P["sky_2"], ec=P["sky_e"], fsize=7.6)
    op_node(ax, 13.88, 2.14, "$p_T^+$", r=0.18, fc=P["peach_2"], ec=P["peach_e"], fsize=7.6)
    op_node(ax, 15.50, 2.52, "$p_R^-$", r=0.18, fc=P["sky_2"], ec=P["sky_e"], fsize=7.6)
    op_node(ax, 15.02, 2.14, "$p_T^-$", r=0.18, fc=P["peach_2"], ec=P["peach_e"], fsize=7.6)
    ax.annotate("", xy=(13.56, 2.40), xytext=(13.74, 2.26), arrowprops=dict(arrowstyle="<->", color="#2E7D32", lw=1.2), zorder=7)
    ax.annotate("", xy=(15.36, 2.40), xytext=(15.16, 2.26), arrowprops=dict(arrowstyle="<->", color="#2E7D32", lw=1.2), zorder=7)
    ax.annotate("", xy=(14.80, 2.14), xytext=(14.10, 2.14), arrowprops=dict(arrowstyle="<->", color="#C53030", lw=1.1, ls="--"), zorder=7)
    ax.text(14.46, 1.66, "Pull Same | Push Margin 0.1", ha="center", va="center", fontsize=7.0, fontweight="bold", color=P["ink"], zorder=6)

    ortho_wire(ax, [(12.35, 2.66), (12.72, 2.66)], color=P["sky_e"], lw=1.05)
    ortho_wire(ax, [(12.35, 1.88), (12.72, 1.88)], color=P["peach_w"], lw=1.05)

    grad_rbox(ax, 16.46, 1.66, 2.48, 1.26, P["lav_1"], P["lav_2"], P["lav_e"], lw=1.0, r=0.10, zorder=3)
    ax.text(17.70, 2.54, "Manifold + Aux Loss", ha="center", va="center", fontsize=7.8, fontweight="bold", zorder=5)
    ax.text(17.70, 2.04, "$0.2\\,\\mathcal{L}_{\\mathrm{proto}} + 0.15\\,\\mathcal{L}_{\\mathrm{aux}}^{T}$\n(Bypasses 0-Init Gates)", ha="center", va="center", fontsize=7.2, zorder=5)
    ortho_wire(ax, [(16.20, 2.28), (16.44, 2.28)], color=P["lav_w"], lw=1.1)

    # Bottom Unified Legend Bar
    rbox(ax, 0.18, 0.12, 19.24, 0.76, fc="#FAFBFD", ec="#64748B", lw=0.95, r=0.12, zorder=2)
    sym_items = [
        (0.58, "+", P["lav_1"],  P["lav_e"],  "Residual Add"),
        (3.25, "C", "#FFFFFF",   P["sky_e"],  "Channel Concat"),
        (6.05, "⊖", P["rose_1"], P["rose_e"], "Conflict $|T{-}R|$"),
        (9.10, "σ", P["yell_1"], P["yell_e"], "Sigmoid Gate"),
    ]
    for sx, sym, fc, ec, lb in sym_items:
        op_node(ax, sx, 0.50, sym, r=0.16, fc=fc, ec=ec, fsize=8.8)
        ax.text(sx + 0.25, 0.50, lb, ha="left", va="center", fontsize=7.9, fontweight="bold", color=P["ink"])

    blk_items = [
        (11.35, P["mint_2"], P["mint_e"], "Frozen / DSConv"),
        (14.15, P["teal_2"], P["teal_e"], "Sharpen / Rescue"),
        (16.95, P["rose_2"], P["rose_e"], "0-Init / Suppress"),
    ]
    for bx, fc, ec, lb in blk_items:
        rbox(ax, bx, 0.37, 0.36, 0.26, fc=fc, ec=ec, lw=0.9, r=0.05, zorder=4)
        ax.text(bx + 0.44, 0.50, lb, ha="left", va="center", fontsize=7.9, fontweight="bold", color=P["ink"])

    fig.savefig(f"{OUT_DIR}/Fig2_Core_Modules_Detail.png")
    fig.savefig(f"{OUT_DIR}/Fig2_Core_Modules_Detail.pdf")
    plt.close(fig)
    print("Saved print-crisp Fig2_Core_Modules_Detail")


if __name__ == "__main__":
    rgb_z, ir_z, mask_z, grad, gate, dlog = get_real_thumbnails()
    draw_fig1_overall(rgb_z, ir_z, mask_z, grad)
    draw_fig2_modules(grad, gate, dlog)
    print(">>> PRINT-CRISP FIG 1 & FIG 2 COMPLETE!")
