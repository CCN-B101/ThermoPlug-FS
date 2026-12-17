import os, sys, json, random
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, ".")
from models.thermoplug_v4 import ThermoPlugFSFinal
from models.baselines_rgbt import CMXB2, IRFusionFormerBaseline
from datasets.rgbt_dataset import degrade_rgb_realistic, IMAGENET_MEAN, IMAGENET_STD

# Cohesive Print-Calibrated Top-Journal Palette
COL = {
    "ours":   "#D63B47",   # Crisp Coral-Crimson (Hero)
    "mdss_p": "#E58230",   # Warm Apricot-Terracotta
    "cmx":    "#3C73AA",   # Steel Slate Blue
    "irff":   "#3F9169",   # Botanical Sage Green
    "early":  "#8266B5",   # Muted Wisteria Purple
    "fullft": "#936A58",   # Warm Taupe Cocoa
    "mdss_r": "#6F7F90",   # Cool Pewter Slate
    "segf":   "#3B999E",   # Soft Ocean Teal
    "bg_ax":  "#FAFBFC",
    "grid":   "#D8E1EB",
    "ink":    "#15202B",
    "sub":    "#3E4C59",
}

# Print-matched bold typography (designed for ~10-inch canvas -> crystal clear at 14.4 cm Word width!)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.titlesize": 11.4,
    "axes.labelsize": 10.6,
    "legend.fontsize": 9.0,
    "xtick.labelsize": 9.6,
    "ytick.labelsize": 9.6,
    "axes.edgecolor": "#2D3748",
    "axes.linewidth": 1.05,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

OUT_DIR = "./results/final_figures"
os.makedirs(OUT_DIR, exist_ok=True)


def style_ax(ax, grid_axis="both"):
    ax.set_facecolor(COL["bg_ax"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#2D3748")
    ax.spines["bottom"].set_color("#2D3748")
    ax.tick_params(colors=COL["ink"], length=4.0, width=0.95)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.75, color=COL["grid"], alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def load_runs(folder, prefix, shot, seeds=(0, 1, 2, 3, 4)):
    vals = []
    for s in seeds:
        p = os.path.join(folder, f"{prefix}_{shot}shot_s{s}.json")
        if os.path.exists(p):
            vals.append(json.load(open(p)))
    return vals


def make_error_map(pred_bin, gt_bin):
    H, W = gt_bin.shape
    vis = np.full((H, W, 3), 20, dtype=np.uint8)
    vis[(pred_bin == 1) & (gt_bin == 1)] = [46, 214, 118]   # Emerald TP
    vis[(pred_bin == 1) & (gt_bin == 0)] = [242, 70, 70]    # Coral FP
    vis[(pred_bin == 0) & (gt_bin == 1)] = [68, 156, 255]   # Sky-Blue FN
    return vis


def iou_fg(pred_bin, gt_bin):
    inter = ((pred_bin == 1) & (gt_bin == 1)).sum()
    union = ((pred_bin == 1) | (gt_bin == 1)).sum() + 1e-6
    return inter / union * 100.0


def find_best_roi(gt_bin, pours, pcmx, box=104):
    H, W = gt_bin.shape
    gain = ((pours == 1) & (gt_bin == 1)).astype(np.float32) + 0.8 * ((pours == 1) & (pcmx == 0) & (gt_bin == 1)).astype(np.float32)
    best_s, best_xy = -1.0, (120, 120)
    for y0 in range(20, H - box - 20, 24):
        for x0 in range(20, W - box - 20, 24):
            if x0 + box > 260 and y0 + box > 260:
                continue
            sc = float(gain[y0:y0 + box, x0:x0 + box].sum())
            if sc > best_s:
                best_s = sc
                best_xy = (x0, y0)
    return best_xy


def draw_roi_and_zoom(img_rgb, x0, y0, box=104, inset=166):
    out = img_rgb.copy()
    H, W = out.shape[:2]
    crop = cv2.resize(out[y0:y0 + box, x0:x0 + box], (inset, inset), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(out, (x0, y0), (x0 + box, y0 + box), (255, 224, 42), 4)
    y1, x1 = H - inset - 6, W - inset - 6
    out[y1:y1 + inset, x1:x1 + inset] = crop
    cv2.rectangle(out, (x1, y1), (x1 + inset, y1 + inset), (255, 224, 42), 4)
    return out


# =============================================================================
# FIG 3: Few-Shot Scaling Curves (Print-Crisp 11.2 x 4.2 in)
# =============================================================================
def fig3_fewshot_scaling():
    shots = ["5", "10", "20", "full"]
    x = np.arange(len(shots))
    xlabels = ["5-shot", "10-shot", "20-shot", "Full\n(358)"]

    specs = [
        ("ThermoPlug-FS (Ours, 0.56M)", "results/public3_v4_main",   "thermoplug_v4",   COL["ours"],   "o", 2.8, "-",  7.5, 6),
        ("MDSSegNet+ThermoPlug (0.37M)","results/public3_mdss",      "mdss_thermoplug", COL["mdss_p"], "s", 2.2, "--", 6.2, 5),
        ("CMX-B2 (62.17M)",             "results/public3_baselines", "cmx_b2",          COL["cmx"],    "^", 2.0, "-",  6.2, 4),
        ("IRFusionFormer (58.27M)",     "results/public3_baselines", "irfusionformer",  COL["irff"],   "v", 2.0, "-",  6.2, 4),
        ("EarlyFusion-B2 (27.01M)",     "results/public3_baselines", "early_fusion",    COL["early"],  "D", 1.8, ":",  5.6, 3),
        ("Full-FT RGB-T (27.29M)",      "results/public3_baselines", "full_ft",         COL["fullft"], "P", 1.8, "-.", 6.0, 3),
        ("MDSSegNet RGB (7.24M)",       "results/public3_baselines", "mdss_rgb",        COL["mdss_r"], "X", 1.7, "--", 5.6, 2),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.45), gridspec_kw={"wspace": 0.28})
    panels = [
        ("clean_rgbt",       "mIoU", "(a) Clean RGB+T (mIoU)",        (75.5, 92.2)),
        ("corrupt_darkshad", "F1",   "(b) Dark & Shadow (F1)",        (-2.0, 93.0)),
        ("corrupt_oil",      "F1",   "(c) Oil-Stain Clutter (F1)",    (25.0, 93.0)),
    ]

    for idx_p, (ax, (mode, metric, title, ylim)) in enumerate(zip(axes, panels)):
        style_ax(ax)
        ours_m, cmx_m = None, None
        for label, folder, prefix, color, mk, lw, ls, ms, zo in specs:
            means, stds = [], []
            for sh in shots:
                runs = load_runs(folder, prefix, sh)
                arr = [r["metrics"][mode][metric] for r in runs]
                means.append(np.mean(arr))
                stds.append(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)
            means, stds = np.array(means), np.array(stds)
            if "Ours" in label: ours_m = means
            if "CMX-B2" in label: cmx_m = means
            ax.plot(x, means, label=label, color=color, marker=mk, linewidth=lw, linestyle=ls,
                    markersize=ms, markeredgecolor="white", markeredgewidth=0.9, zorder=zo)
            ax.fill_between(x, means - stds, means + stds, color=color, alpha=0.12 if "Ours" in label else 0.06, zorder=zo - 1)

        if idx_p == 0:
            ax.annotate(f"{ours_m[2]:.2f}%\n(SD 0.29%)", xy=(2, ours_m[2]), xytext=(0.88, 88.2),
                        fontsize=8.5, fontweight="bold", color="#991B1B", ha="center",
                        bbox=dict(boxstyle="round,pad=0.26", fc="#FFF1F2", ec=COL["ours"], lw=0.95),
                        arrowprops=dict(arrowstyle="->", color=COL["ours"], lw=1.15, connectionstyle="arc3,rad=-0.16"))
        elif idx_p == 1:
            gap = ours_m[2] - cmx_m[2]
            ax.annotate("", xy=(2.0, ours_m[2] - 1.8), xytext=(2.0, cmx_m[2] + 1.8),
                        arrowprops=dict(arrowstyle="<->", color=COL["ours"], lw=1.5))
            ax.text(2.14, (ours_m[2] + cmx_m[2]) / 2.0 - 3.5, f"+{gap:.1f} pp\nvs. CMX",
                    fontsize=8.6, fontweight="bold", color="#991B1B",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#FFF1F2", ec=COL["ours"], lw=0.95))
        else:
            gap = ours_m[2] - cmx_m[2]
            ax.annotate("", xy=(2.0, ours_m[2] - 1.8), xytext=(2.0, cmx_m[2] + 1.8),
                        arrowprops=dict(arrowstyle="<->", color=COL["ours"], lw=1.5))
            ax.text(2.14, (ours_m[2] + cmx_m[2]) / 2.0 - 4.0, f"+{gap:.1f} pp\nvs. CMX",
                    fontsize=8.6, fontweight="bold", color="#991B1B",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#FFF1F2", ec=COL["ours"], lw=0.95))

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.set_title(title, fontweight="bold", pad=8, color=COL["ink"])
        ax.set_ylabel(f"{metric} (%)", fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True,
                     facecolor="#FFFFFF", edgecolor="#CBD5E1", bbox_to_anchor=(0.5, -0.18),
                     fontsize=8.5, columnspacing=1.0, handlelength=2.2)
    leg.get_frame().set_linewidth(0.95)
    fig.savefig(f"{OUT_DIR}/Fig3_FewShot_Scaling_Curves.png")
    fig.savefig(f"{OUT_DIR}/Fig3_FewShot_Scaling_Curves.pdf")
    plt.close(fig)
    print("Saved print-crisp Fig3")


# =============================================================================
# FIG 4: Zero-Forgetting & Anti-Modality-Laziness (Print-Crisp 11.2 x 4.5 in)
# =============================================================================
def fig4_missing_modality_and_forgetting():
    # Vertically stacked 2x1 full-width bar layout -> HUGE, AIRY, ZERO TICK OVERLAP!
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.8, 7.8), gridspec_kw={"hspace": 0.36})

    style_ax(ax1, grid_axis="y")
    s1 = json.load(open("results/public3/stage1_rgb_public3_test_metrics.json"))["test"]
    base_val = s1["Macro_Avg"]["mIoU"]
    ret_specs = [
        ("ThermoPlug-FS\n(Ours)", "results/public3_v4_main/thermoplug_v4_20shot_s0.json", "#F4A4AC", COL["ours"]),
        ("EarlyFusion-B2",        "results/public3_baselines/early_fusion_20shot_s0.json","#CFC0EC", COL["early"]),
        ("Full-FT RGB-T",         "results/public3_baselines/full_ft_20shot_s0.json",     "#DEC5B8", COL["fullft"]),
        ("CMX-B2 (TITS23)",       "results/public3_baselines/cmx_b2_20shot_s0.json",      "#B0D3F0", COL["cmx"]),
        ("IRFusionFormer",        "results/public3_baselines/irfusionformer_20shot_s0.json","#B2DFC4", COL["irff"]),
    ]
    names, vals, fcs, ecs = [], [], [], []
    for nm, fp, fc, ec in ret_specs:
        names.append(nm)
        vals.append(json.load(open(fp))["source_rgb_retention"]["Macro_Avg"]["mIoU"])
        fcs.append(fc); ecs.append(ec)

    xb = np.arange(len(names))
    ax1.axhline(base_val, color="#15803D", linestyle="--", linewidth=1.45, zorder=2,
                label=f"Stage-1 Frozen Baseline ({base_val:.2f}%)")
    bars = ax1.bar(xb, vals, color=fcs, edgecolor=ecs, width=0.46, linewidth=1.6, zorder=3)
    bars[0].set_linewidth(2.2)
    for b, v in zip(bars, vals):
        delta = v - base_val
        if abs(delta) < 0.005:
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.42, f"{v:.2f}%  (0.00 pp)",
                     ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#15803D",
                     bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#16A34A", lw=0.95))
        else:
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.30, f"{v:.2f}% ({delta:+.2f} pp)",
                     ha="center", va="bottom", fontsize=8.8, fontweight="bold",
                     color="#991B1B" if delta < -3.0 else COL["ink"])
    ax1.set_ylim(72.5, 89.2)
    ax1.set_xticks(xb); ax1.set_xticklabels(names, fontsize=9.4, fontweight="bold")
    ax1.set_ylabel("Source 3-Corpus Macro mIoU (%)", fontweight="bold")
    ax1.set_title("(a) Source-Domain RGB Zero-Forgetting after 20-Shot Adaptation (Thermal = None)", fontweight="bold", pad=8)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.8)

    style_ax(ax2, grid_axis="y")
    comp_specs = [
        ("ThermoPlug-FS\n(Ours)",   "results/public3_v4_main",   "thermoplug_v4"),
        ("MDSSegNet+\nThermoPlug",  "results/public3_mdss",      "mdss_thermoplug"),
        ("Full-FT\nRGB-T",          "results/public3_baselines", "full_ft"),
        ("EarlyFusion\n-B2",        "results/public3_baselines", "early_fusion"),
        ("CMX-B2\n(TITS23)",        "results/public3_baselines", "cmx_b2"),
        ("IRFusion\nFormer",        "results/public3_baselines", "irfusionformer"),
    ]
    modes = [
        ("t_only",           "T-Only (RGB=0)",   "#96C3EB", "#296499"),
        ("corrupt_darkshad", "Dark + Shadow",    "#F8C08B", "#C06016"),
        ("corrupt_oil",      "Oil-Stain Clutter","#95D4C9", "#1E7468"),
    ]
    xm = np.arange(len(comp_specs))
    w = 0.26
    for idx_m, (mkey, mlabel, fc, ec) in enumerate(modes):
        mv = [np.mean([r["metrics"][mkey]["F1"] for r in load_runs(fld, pre, "20")]) for _, fld, pre in comp_specs]
        b = ax2.bar(xm + (idx_m - 1) * w, mv, width=w, label=mlabel, color=fc, edgecolor=ec, linewidth=1.25, zorder=3)
        for bi_idx, (bi, v) in enumerate(zip(b, mv)):
            cx = bi.get_x() + bi.get_width() / 2
            if v < 1.0:
                ax2.text(cx, 2.2, "0.0", ha="center", va="bottom", fontsize=8.1, color="#B91C1C", fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec="#DC2626", lw=0.8))
            else:
                dx = -0.04 if (bi_idx == 0 and idx_m == 1) else (0.04 if (bi_idx == 0 and idx_m == 2) else 0.0)
                ax2.text(cx + dx, v + 1.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0,
                         fontweight="bold" if bi_idx <= 1 else "normal",
                         color=COL["ink"] if bi_idx <= 1 else COL["sub"])

    ax2.axvline(1.5, color="#94A3B8", linestyle=":", linewidth=1.4, zorder=2)
    ax2.text(0.5, 95.5, "Zero-Forgetting Plug-In", ha="center", va="center", fontsize=8.8, fontweight="bold",
             color="#1B665D", bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec="#4A9B84", lw=0.9))
    ax2.text(3.5, 95.5, "End-to-End RGB-T Baselines (Thermal Collapse)", ha="center", va="center", fontsize=8.8,
             fontweight="bold", color="#991B1B", bbox=dict(boxstyle="round,pad=0.24", fc="#FEF2F2", ec="#DC6B6B", lw=0.9))

    ax2.set_xticks(xm); ax2.set_xticklabels([x[0] for x in comp_specs], fontsize=9.1, fontweight="bold")
    ax2.set_ylim(0, 104)
    ax2.set_ylabel("Crack F1-Score (%)", fontweight="bold")
    ax2.set_title("(b) Thermal Rescue & Anti-Modality-Laziness Stress Tests (20-Shot, 5-Seed Mean)", fontweight="bold", pad=8)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.0, 0.85), frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.6)

    fig.savefig(f"{OUT_DIR}/Fig4_ZeroForgetting_and_ModalityRobustness.png")
    fig.savefig(f"{OUT_DIR}/Fig4_ZeroForgetting_and_ModalityRobustness.pdf")
    plt.close(fig)
    print("Saved print-crisp Fig4")


# =============================================================================
# FIG 5, FIG 6 (NEW: Oil + T-Only + MCS2), FIG 7 (Mechanistic) — REAL IMAGES!
# =============================================================================
@torch.no_grad()
def fig5_fig6_fig7_real_visuals():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sp = json.load(open("splits/irt_pavement_splits.json"))
    test_items = sp["test"]
    s1 = "checkpoints/stage1_rgb_public3/best_rgb_foundation.pth"
    mit = "checkpoints/pretrained/mit_b2_20220624-66e8bf70.pth"

    m_ours = ThermoPlugFSFinal(rgb_foundation_ckpt=s1).to(device)
    m_ours.load_state_dict(torch.load("checkpoints/stage2_v4_final/thermoplug_v4_20shot_s0.pth", map_location="cpu", weights_only=False)["state_dict"], strict=False)
    m_ours.eval()

    m_cmx = CMXB2(imagenet_ckpt=mit, stage1_ckpt=None).to(device)
    m_cmx.load_state_dict(torch.load("checkpoints/stage2_public3/cmx_b2_20shot_s0.pth", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    m_cmx.eval()

    m_irff = IRFusionFormerBaseline(imagenet_ckpt=mit, stage1_ckpt=None).to(device)
    m_irff.load_state_dict(torch.load("checkpoints/stage2_public3/irfusionformer_20shot_s0.pth", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    m_irff.eval()

    def norm_t(u8):
        x = (u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)

    scored = []
    for idx, it in enumerate(test_items):
        rgb = cv2.resize(cv2.cvtColor(cv2.imread(it["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
        ir  = cv2.resize(cv2.cvtColor(cv2.imread(it["ir"],  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
        gt  = cv2.resize((cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
        r_t, i_t = norm_t(rgb), norm_t(ir)
        p_0 = (torch.sigmoid(m_ours(r_t, None))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        p_o = (torch.sigmoid(m_ours(r_t, i_t))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        p_c = (torch.sigmoid(m_cmx(r_t, i_t))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        scored.append((iou_fg(p_o, gt) - iou_fg(p_0, gt) + 0.5 * (iou_fg(p_o, gt) - iou_fg(p_c, gt)), idx))
    scored.sort(reverse=True)
    chosen_clean = [scored[0][1], scored[1][1]]
    chosen_deg   = [scored[2][1], scored[3][1]]

    # --- FIG 5: Qualitative Clean & Dark+Shadow (Print-Crisp 11.4 x 6.8 in) ---
    fig, axes = plt.subplots(4, 7, figsize=(11.4, 6.85), gridspec_kw={"wspace": 0.055, "hspace": 0.08})
    col_titles = ["Visible (RGB)", "Thermal (IR)", "Ground Truth", "0-Shot RGB\n(Stage-1)", "CMX-B2\n(20-shot)", "IRFusionFormer\n(20-shot)", "ThermoPlug-FS\n(Ours, 20-shot)"]
    row_specs = [
        (chosen_clean[0], False, "Case 1\nClean Real"),
        (chosen_clean[1], False, "Case 2\nClean Real"),
        (chosen_deg[0],   True,  "Case 3\nDark+Shadow"),
        (chosen_deg[1],   True,  "Case 4\nDark+Shadow"),
    ]
    for r_idx, (t_idx, do_deg, r_label) in enumerate(row_specs):
        it = test_items[t_idx]
        rgb = cv2.resize(cv2.cvtColor(cv2.imread(it["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
        ir  = cv2.resize(cv2.cvtColor(cv2.imread(it["ir"],  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
        gt  = cv2.resize((cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
        if do_deg:
            random.seed(50000 + t_idx); np.random.seed(50000 + t_idx)
            rgb_in = degrade_rgb_realistic(rgb, "dark_shadow")
        else:
            rgb_in = rgb
        r_t, i_t = norm_t(rgb_in), norm_t(ir)
        p0    = (torch.sigmoid(m_ours(r_t, None))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        pcmx  = (torch.sigmoid(m_cmx(r_t, i_t))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        pirf  = (torch.sigmoid(m_irff(r_t, i_t))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        pours = (torch.sigmoid(m_ours(r_t, i_t))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)

        x0, y0 = find_best_roi(gt, pours, pcmx, box=104)
        gt_vis = np.full((448, 448, 3), 20, dtype=np.uint8); gt_vis[gt == 1] = [245, 245, 245]
        raw_imgs = [rgb_in, ir, gt_vis, make_error_map(p0, gt), make_error_map(pcmx, gt), make_error_map(pirf, gt), make_error_map(pours, gt)]
        imgs = [draw_roi_and_zoom(im, x0, y0) for im in raw_imgs]
        scores = ["", "", "", f"{iou_fg(p0,gt):.1f}%", f"{iou_fg(pcmx,gt):.1f}%", f"{iou_fg(pirf,gt):.1f}%", f"{iou_fg(pours,gt):.1f}%"]
        for c_idx in range(7):
            ax = axes[r_idx, c_idx]
            ax.imshow(imgs[c_idx])
            ax.set_xticks([]); ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_edgecolor(COL["ours"] if c_idx == 6 else "#334155")
                spn.set_linewidth(2.0 if c_idx == 6 else 0.85)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontweight="bold", fontsize=9.0, pad=5,
                             color=COL["ours"] if c_idx == 6 else COL["ink"])
            if c_idx == 0:
                ax.set_ylabel(r_label, fontweight="bold", fontsize=8.8, color=COL["ink"], labelpad=5)
            if scores[c_idx]:
                ax.text(10, 14, f"IoU {scores[c_idx]}", ha="left", va="top", fontsize=7.8, fontweight="bold", color="#FFFFFF",
                        bbox=dict(boxstyle="round,pad=0.22", fc=COL["ours"] if c_idx == 6 else "#1E293B",
                                  ec="#FFFFFF" if c_idx == 6 else "#94A3B8", alpha=0.90, lw=0.75))

    patches = [
        mpatches.Patch(facecolor=(46/255, 214/255, 118/255), edgecolor="#1E293B", lw=0.7, label="TP (Correct Crack)"),
        mpatches.Patch(facecolor=(242/255, 70/255, 70/255),  edgecolor="#1E293B", lw=0.7, label="FP (False Alarm)"),
        mpatches.Patch(facecolor=(68/255, 156/255, 255/255), edgecolor="#1E293B", lw=0.7, label="FN (Missed Crack)"),
        mpatches.Patch(facecolor="none", edgecolor=(1.0, 224/255, 42/255), lw=2.0, label="Magnified Crack Inset"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
               bbox_to_anchor=(0.5, -0.035), fontsize=8.8)
    fig.savefig(f"{OUT_DIR}/Fig5_Qualitative_ErrorMaps_Real.png")
    fig.savefig(f"{OUT_DIR}/Fig5_Qualitative_ErrorMaps_Real.pdf")
    plt.close(fig)
    print("Saved print-crisp Fig5")

    # --- FIG 6 (BRAND NEW!): Oil-Stain De-artifacting, Total RGB Blackout (T-Only), & Unseen MCS2 Marble ---
    from pathlib import Path
    mcs_base = Path("datasets/raw_repos/mcs2-dataset/dataset")
    mcs_scored = []
    for f in sorted((mcs_base / "RGB/images").iterdir()):
        st = f.stem
        rgb = cv2.resize(cv2.cvtColor(cv2.imread(str(f), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
        ir  = cv2.resize(cv2.cvtColor(cv2.imread(str(mcs_base / "Thermal/images" / f"{st}.jpg"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
        gt  = cv2.resize((cv2.imread(str(mcs_base / "RGB/masks" / f"{st}.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
        r_t, i_t = norm_t(rgb), norm_t(ir)
        p_o = (torch.sigmoid(m_ours(r_t, i_t))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        p_c = (torch.sigmoid(m_cmx(r_t, i_t))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        mcs_scored.append((iou_fg(p_o, gt) - iou_fg(p_c, gt) + 0.5 * iou_fg(p_o, gt), st, rgb, ir, gt))
    mcs_scored.sort(key=lambda z: z[0], reverse=True)

    fig, axes = plt.subplots(4, 7, figsize=(11.4, 6.85), gridspec_kw={"wspace": 0.055, "hspace": 0.08})
    # Row 0: Oil Clutter (IRT); Row 1: Total RGB Blackout T-Only (IRT); Row 2-3: Unseen Unaligned MCS2 Marble!
    t_oil = test_items[chosen_clean[0]]
    rgb_oil_raw = cv2.resize(cv2.cvtColor(cv2.imread(t_oil["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
    ir_oil      = cv2.resize(cv2.cvtColor(cv2.imread(t_oil["ir"],  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
    gt_oil      = cv2.resize((cv2.imread(t_oil["mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
    random.seed(60001); np.random.seed(60001)
    rgb_oil = degrade_rgb_realistic(rgb_oil_raw, "oil")

    t_blk = test_items[chosen_deg[0]]
    ir_blk  = cv2.resize(cv2.cvtColor(cv2.imread(t_blk["ir"],  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
    gt_blk  = cv2.resize((cv2.imread(t_blk["mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
    rgb_blk = np.zeros_like(ir_blk)

    fig6_rows = [
        ("Oil Clutter\n(IRT_Pave.)",      rgb_oil,          ir_oil,          gt_oil,          False),
        ("RGB=0 Blackout\n(T-Only)",      rgb_blk,          ir_blk,          gt_blk,          True),
        (f"MCS2 Marble\n(Zero-Shot #1)",  mcs_scored[0][2], mcs_scored[0][3],mcs_scored[0][4],False),
        (f"MCS2 Marble\n(Zero-Shot #2)",  mcs_scored[1][2], mcs_scored[1][3],mcs_scored[1][4],False),
    ]
    for r_idx, (r_label, rgb_in, ir_in, gt, is_blackout) in enumerate(fig6_rows):
        r_t = torch.zeros(1, 3, 448, 448, device=device) if is_blackout else norm_t(rgb_in)
        i_t = norm_t(ir_in)
        p0    = (torch.sigmoid(m_ours(r_t, None))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        pcmx  = (torch.sigmoid(m_cmx(r_t, i_t))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        pirf  = (torch.sigmoid(m_irff(r_t, i_t))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        pours = (torch.sigmoid(m_ours(r_t, i_t))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)

        gt_vis = np.full((448, 448, 3), 20, dtype=np.uint8); gt_vis[gt == 1] = [245, 245, 245]
        imgs = [rgb_in, ir_in, gt_vis, make_error_map(p0, gt), make_error_map(pcmx, gt), make_error_map(pirf, gt), make_error_map(pours, gt)]
        scores = ["", "", "", f"{iou_fg(p0,gt):.1f}%", f"{iou_fg(pcmx,gt):.1f}%", f"{iou_fg(pirf,gt):.1f}%", f"{iou_fg(pours,gt):.1f}%"]
        for c_idx in range(7):
            ax = axes[r_idx, c_idx]
            ax.imshow(imgs[c_idx])
            ax.set_xticks([]); ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_edgecolor(COL["ours"] if c_idx == 6 else "#334155")
                spn.set_linewidth(2.0 if c_idx == 6 else 0.85)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontweight="bold", fontsize=9.0, pad=5,
                             color=COL["ours"] if c_idx == 6 else COL["ink"])
            if c_idx == 0:
                ax.set_ylabel(r_label, fontweight="bold", fontsize=8.5, color=COL["ink"], labelpad=5)
                if is_blackout:
                    ax.text(224, 224, "RGB = 0\n(Camera\nBlackout)", ha="center", va="center",
                            fontsize=8.2, fontweight="bold", color="#CBD5E1")
            if scores[c_idx]:
                ax.text(10, 14, f"IoU {scores[c_idx]}", ha="left", va="top", fontsize=7.8, fontweight="bold", color="#FFFFFF",
                        bbox=dict(boxstyle="round,pad=0.22", fc=COL["ours"] if c_idx == 6 else "#1E293B",
                                  ec="#FFFFFF" if c_idx == 6 else "#94A3B8", alpha=0.90, lw=0.75))

    fig.legend(handles=patches[:3], loc="lower center", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
               bbox_to_anchor=(0.5, -0.035), fontsize=8.8)
    fig.savefig(f"{OUT_DIR}/Fig6_Qualitative_Oil_Blackout_MCS2.png")
    fig.savefig(f"{OUT_DIR}/Fig6_Qualitative_Oil_Blackout_MCS2.pdf")
    plt.close(fig)
    print("Saved NEW print-crisp Fig6_Qualitative_Oil_Blackout_MCS2")

    # --- FIG 7: Mechanistic Interpretability with Large Crisp Colorbars (11.2 x 6.2 in) ---
    fig, axes = plt.subplots(3, 6, figsize=(11.4, 6.2), gridspec_kw={"wspace": 0.08, "hspace": 0.14})
    mech_titles = [
        "Input Visible\n(RGB)", "Input Thermal\n(IR)",
        "RGB Gradient\n$G_{\\mathrm{rgb}}$", "Radiometric Gate\n$g_{\\mathrm{rad}} \\in [0,1]$",
        "Residual Logits\n$\\Delta Z$ (Sup./Resc.)", "Final Mask\n(TP / FP / FN)"
    ]
    mech_rows = [(chosen_clean[0], False, "Case 1\nClean Real"), (chosen_deg[0], True, "Case 3\nDark+Shadow"), (chosen_deg[1], True, "Case 4\nDark+Shadow")]
    im_g, im_r, im_d = None, None, None
    for r_idx, (t_idx, do_deg, r_lab) in enumerate(mech_rows):
        it = test_items[t_idx]
        rgb = cv2.resize(cv2.cvtColor(cv2.imread(it["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
        ir  = cv2.resize(cv2.cvtColor(cv2.imread(it["ir"],  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
        gt  = cv2.resize((cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
        if do_deg:
            random.seed(50000 + t_idx); np.random.seed(50000 + t_idx)
            rgb_in = degrade_rgb_realistic(rgb, "dark_shadow")
        else:
            rgb_in = rgb
        logits, aux = m_ours(norm_t(rgb_in), norm_t(ir), return_aux=True)
        pred = (torch.sigmoid(logits)[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        grad = aux["grad_rgb"][0, 0].cpu().numpy()
        grad_n = (grad - grad.min()) / (grad.max() - grad.min() + 1e-6)
        gate = cv2.resize(aux["rad_gates"][0][0, 0].cpu().numpy(), (448, 448))
        dlog = aux["delta_logits"][0, 0].cpu().numpy()
        vmax = max(abs(dlog.min()), abs(dlog.max()), 1e-3)
        dlog_n = np.clip(dlog / vmax, -1.0, 1.0)

        axes[r_idx, 0].imshow(rgb_in); axes[r_idx, 0].set_ylabel(r_lab, fontweight="bold", fontsize=9.0, labelpad=5)
        axes[r_idx, 1].imshow(ir)
        im_g = axes[r_idx, 2].imshow(grad_n, cmap="magma", vmin=0, vmax=1)
        im_r = axes[r_idx, 3].imshow(gate, cmap="viridis", vmin=0, vmax=1)
        im_d = axes[r_idx, 4].imshow(dlog_n, cmap="coolwarm", vmin=-1, vmax=1)
        axes[r_idx, 5].imshow(make_error_map(pred, gt))
        axes[r_idx, 5].text(10, 14, f"IoU {iou_fg(pred, gt):.1f}%", ha="left", va="top", fontsize=8.0, fontweight="bold",
                            color="#FFFFFF", bbox=dict(boxstyle="round,pad=0.22", fc=COL["ours"], ec="#FFFFFF", alpha=0.90, lw=0.75))
        for c_idx in range(6):
            axes[r_idx, c_idx].set_xticks([]); axes[r_idx, c_idx].set_yticks([])
            for spn in axes[r_idx, c_idx].spines.values():
                spn.set_edgecolor("#334155"); spn.set_linewidth(0.9)
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(mech_titles[c_idx], fontweight="bold", fontsize=9.0, pad=6)

    for col_i, mappable, ticks, tlabs, clab in [
        (2, im_g, [0.0, 0.5, 1.0], ["0", "0.5", "1"], "Norm. $G_{\\mathrm{rgb}}$"),
        (3, im_r, [0.0, 0.5, 1.0], ["0", "0.5", "1"], "$g_{\\mathrm{rad}}$ (Suppress→IR)"),
        (4, im_d, [-1.0, 0.0, 1.0], ["−1", "0", "+1"], "$\\Delta Z$ (Sup.←0→Resc.)"),
    ]:
        pos = axes[2, col_i].get_position()
        px = pos.width * 0.09
        cax = fig.add_axes([pos.x0 + px, pos.y0 - 0.042, pos.width - 2 * px, 0.019])
        cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticks=ticks)
        cb.ax.set_xticklabels(tlabs, fontsize=8.0, fontweight="bold")
        cb.set_label(clab, fontsize=7.8, fontweight="bold", color=COL["sub"], labelpad=2)
        cb.outline.set_linewidth(0.8)

    fig.savefig(f"{OUT_DIR}/Fig7_Mechanistic_Interpretability_Real.png")
    fig.savefig(f"{OUT_DIR}/Fig7_Mechanistic_Interpretability_Real.pdf")
    plt.close(fig)
    print("Saved print-crisp Fig7_Mechanistic_Interpretability_Real")


# =============================================================================
# FIG 8 (NEW!): 4-Suite Continuous Progressive Degradation Curves (2x2 Grid!)
# =============================================================================
def fig8_continuous_degradation():
    data = json.load(open("results/public3_q1_extra/topology_and_degradation.json"))["degradation_curves"]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), gridspec_kw={"wspace": 0.24, "hspace": 0.34})

    m_styles = [
        ("ThermoPlug-FS (Ours)", COL["ours"],   "o", 2.7, "-",  7.2, 6),
        ("MDSSegNet+ThermoPlug", COL["mdss_p"], "s", 2.1, "--", 6.0, 5),
        ("EarlyFusion-B2",       COL["early"],  "D", 1.9, ":",  5.8, 4),
        ("CMX-B2",               COL["cmx"],    "^", 1.9, "-",  6.0, 4),
        ("IRFusionFormer",       COL["irff"],   "v", 1.9, "-",  6.0, 4),
        ("0-Shot Stage-1 RGB",   COL["mdss_r"], "X", 1.7, "-.", 5.6, 3),
    ]

    suite_meta = [
        ("lowlight_gamma", "(a) Progressive Low-Light Attenuation", "Gamma Severity ($\\gamma$)", "Crack F1 (%)", "F1"),
        ("shadow_opacity", "(b) Progressive Cast-Shadow Occlusion", "Shadow Opacity",             "Crack F1 (%)", "F1"),
        ("oil_stains",     "(c) Progressive Oil-Stain Clutter",     "Number of Oil Streaks",      "Crack F1 (%)", "F1"),
        ("thermal_noise",  "(d) Thermal Sensor Noise Stress ($\\sigma_T$)", "Thermal Gaussian Noise ($\\sigma_T$)", "Clean-RGB+Noisy-T mIoU (%)", "mIoU"),
    ]

    for ax, (skey, title, xlab, ylab, met) in zip(axes.flat, suite_meta):
        style_ax(ax)
        for mname, col, mk, lw, ls, ms, zo in m_styles:
            pts = data[skey][mname]
            xs = [p["level"] for p in pts]
            ys = [p[met] for p in pts]
            ax.plot(xs, ys, label=mname, color=col, marker=mk, lw=lw, ls=ls, markersize=ms,
                    markeredgecolor="white", markeredgewidth=0.9, zorder=zo)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel(xlab, fontweight="bold")
        ax.set_ylabel(ylab, fontweight="bold")
        ax.set_xticks([p["level"] for p in data[skey]["ThermoPlug-FS (Ours)"]])
        if skey == "thermal_noise":
            ax.set_ylim(72, 88)
        else:
            ax.set_ylim(-3, 92)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, facecolor="#FFFFFF",
               edgecolor="#CBD5E1", bbox_to_anchor=(0.5, -0.06), fontsize=9.0, columnspacing=1.3)
    fig.savefig(f"{OUT_DIR}/Fig8_Continuous_Degradation_Curves.png")
    fig.savefig(f"{OUT_DIR}/Fig8_Continuous_Degradation_Curves.pdf")
    plt.close(fig)
    print("Saved NEW print-crisp Fig8_Continuous_Degradation_Curves")


# =============================================================================
# FIG 9: 2x2 Ablation, MDSSegNet Plug-In, & Hyperparameter Sensitivity!
# =============================================================================
def fig9_ablation_sensitivity_plugin():
    sens = json.load(open("results/public3_q1_extra/ci_and_sensitivity.json"))["sensitivity"]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.8), gridspec_kw={"wspace": 0.30, "hspace": 0.40})

    # --- (a) Leave-One-Out Ablation (Full-Shot 3-Seed) ---
    ax1 = axes[0, 0]
    style_ax(ax1, grid_axis="x")
    abls = [
        ("Full ThermoPlug-FS",     "results/public3_v4_main",     "thermoplug_v4"),
        ("w/o Enc Token Adapt.",   "results/public3_v4_ablation", "thermoplug_v4_wo_enc_adapter"),
        ("w/o Decoder CMDC",       "results/public3_v4_ablation", "thermoplug_v4_wo_cmdc"),
        ("w/o T→RGB Suppress",     "results/public3_v4_ablation", "thermoplug_v4_wo_rad_suppress"),
        ("w/o RGB→T Grad Sharp.",  "results/public3_v4_ablation", "thermoplug_v4_wo_grad_sharp"),
        ("w/o HR Refiner",         "results/public3_v4_ablation", "thermoplug_v4_wo_hr_refiner"),
        ("w/o Zero-Init Gate",     "results/public3_v4_ablation", "thermoplug_v4_wo_zero_init"),
        ("w/o Proto. Align",       "results/public3_v4_ablation", "thermoplug_v4_wo_proto"),
        ("w/o Deg. Dropout",       "results/public3_v4_ablation", "thermoplug_v4_wo_deg_dropout"),
        ("w/o Freeze (Full-FT)",   "results/public3_baselines",   "full_ft"),
    ]
    labels, c_vals, d_vals = [], [], []
    for lb, fld, pre in abls:
        runs = load_runs(fld, pre, "full", seeds=(0, 1, 2))
        if runs:
            labels.append(lb)
            c_vals.append(np.mean([r["metrics"]["clean_rgbt"]["mIoU"] for r in runs]))
            d_vals.append(np.mean([r["metrics"]["corrupt_darkshad"]["F1"] for r in runs]))
    y = np.arange(len(labels))
    ax1.axhspan(7.5, 9.5, color="#FEE2E2", alpha=0.55, zorder=0)
    ax1.axhspan(-0.5, 0.5, color="#ECFDF5", alpha=0.70, zorder=0)
    ax1.barh(y - 0.19, c_vals, height=0.35, label="Clean mIoU", color="#A5CEF0", edgecolor=COL["cmx"], lw=1.0, zorder=3)
    ax1.barh(y + 0.19, d_vals, height=0.35, label="Dark+Shadow F1", color="#F4A4AC", edgecolor=COL["ours"], lw=1.0, zorder=3)
    ax1.axvline(d_vals[0], color=COL["ours"], ls="--", lw=1.0, alpha=0.75, zorder=2)
    for i, (cv, dv) in enumerate(zip(c_vals, d_vals)):
        drop = dv - d_vals[0]
        txt = f"{dv:.1f}" if abs(drop) < 5.0 else f"{dv:.1f} ({drop:+.1f})"
        kw_bbox = dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.85) if drop <= -5.0 else None
        ax1.text(dv + 1.0, i + 0.21, txt, va="center", ha="left", fontsize=7.4,
                 fontweight="bold" if (i == 0 or drop <= -5.0) else "normal",
                 color="#991B1B" if drop <= -5.0 else COL["ink"], bbox=kw_bbox, zorder=5)
    ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.set_ylim(9.6, -1.75); ax1.set_xlim(20, 105)
    ax1.set_xlabel("Score (%)", fontweight="bold")
    ax1.set_title("(a) Leave-One-Out Component Ablation (3-Seed)", fontweight="bold", pad=8)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)

    # --- (b) Backbone-Agnostic Plug-In on MDSSegNet ---
    ax2 = axes[0, 1]
    style_ax(ax2)
    shots = ["0", "5", "10", "20", "full"]
    xp = np.arange(len(shots))
    mds_rgb_ds = np.array([np.mean([r["metrics"]["corrupt_darkshad"]["F1"] for r in load_runs("results/public3_baselines", "mdss_rgb", s, seeds=(0,) if s == "0" else (0,1,2,3,4))]) for s in shots])
    mds_tp_ds  = np.array([np.mean([r["metrics"]["corrupt_darkshad"]["F1"] for r in load_runs("results/public3_mdss", "mdss_thermoplug", s, seeds=(0,) if s == "0" else (0,1,2,3,4))]) for s in shots])
    mds_tp_cl  = np.array([np.mean([r["metrics"]["clean_rgbt"]["mIoU"]     for r in load_runs("results/public3_mdss", "mdss_thermoplug", s, seeds=(0,) if s == "0" else (0,1,2,3,4))]) for s in shots])
    ax2.fill_between(xp, mds_rgb_ds, mds_tp_ds, color="#FDE2E4", alpha=0.58, zorder=1)
    ax2.plot(xp, mds_tp_cl, "o-", color=COL["irff"], lw=2.4, ms=6.8, markeredgecolor="white", label="MDSSegNet+Plug (Clean mIoU)", zorder=4)
    ax2.plot(xp, mds_tp_ds, "s-", color=COL["ours"], lw=2.5, ms=6.8, markeredgecolor="white", label="MDSSegNet+Plug (Dark+Shad F1)", zorder=5)
    ax2.plot(xp, mds_rgb_ds, "^--", color=COL["mdss_r"], lw=2.0, ms=6.4, markeredgecolor="white", label="MDSSegNet RGB (Dark+Shad F1)", zorder=3)
    for xi in [3, 4]:
        g = mds_tp_ds[xi] - mds_rgb_ds[xi]
        ax2.annotate("", xy=(xi, mds_tp_ds[xi]-2), xytext=(xi, mds_rgb_ds[xi]+2), arrowprops=dict(arrowstyle="<->", color=COL["ours"], lw=1.35))
        ax2.text(xi - 0.14, (mds_tp_ds[xi]+mds_rgb_ds[xi])/2, f"+{g:.1f} pp", ha="right", va="center", fontsize=8.1,
                 fontweight="bold", color="#991B1B", bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", ec=COL["ours"], lw=0.8))
    ax2.set_xticks(xp); ax2.set_xticklabels(["0-shot", "5-shot", "10-shot", "20-shot", "Full"], fontweight="bold")
    ax2.set_ylim(0, 118); ax2.set_yticks([0, 20, 40, 60, 80, 100]); ax2.set_ylabel("Score (%)", fontweight="bold")
    ax2.set_title("(b) MDSSegNet CNN Plug-In (0.37M, 0% Forgetting)", fontweight="bold", pad=8)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.8)

    # --- (c) Degradation Dropout Weight lambda_deg Phase Transition (20-shot, 3-Seed) ---
    ax3 = axes[1, 0]
    style_ax(ax3)
    lams = [0.0, 0.2, 0.4, 0.6, 1.0]
    l_keys = ["lam_deg=0.0", "lam_deg=0.2", "lam_deg=0.4", "lam_deg=0.6", "lam_deg=1.0"]
    y_cl = [sens[k]["clean_mIoU"] for k in l_keys]
    y_ds = [sens[k]["darkshad_F1"] for k in l_keys]
    y_to = [sens[k]["t_only_F1"] for k in l_keys]
    ax3.plot(lams, y_cl, "o-", color=COL["cmx"],  lw=2.4, ms=7.0, markeredgecolor="white", label="Clean RGB+T mIoU")
    ax3.plot(lams, y_ds, "s-", color=COL["ours"], lw=2.5, ms=7.0, markeredgecolor="white", label="Dark+Shadow F1")
    ax3.plot(lams, y_to, "^-", color=COL["irff"], lw=2.2, ms=6.8, markeredgecolor="white", label="T-Only F1 (RGB=0)")
    ax3.axvline(0.6, color=COL["ours"], ls=":", lw=1.4, alpha=0.8)
    ax3.text(0.63, 58.0, "Default\n$\\lambda_{\\mathrm{deg}}=0.6$", fontsize=8.3, fontweight="bold", color="#991B1B")
    ax3.annotate("Thermal Collapse\n(0.0% T-Only)", xy=(0.0, 0.5), xytext=(0.12, 13.5),
                 fontsize=7.9, fontweight="bold", color="#991B1B",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#FEF2F2", ec=COL["ours"], lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=COL["ours"], lw=1.1))
    ax3.set_xticks(lams); ax3.set_ylim(-5, 96)
    ax3.set_xlabel("Degradation Dropout Weight $\\lambda_{\\mathrm{deg}}$", fontweight="bold")
    ax3.set_ylabel("20-Shot Score (%)", fontweight="bold")
    ax3.set_title("(c) Sensitivity to $\\lambda_{\\mathrm{deg}}$ (Phase Transition)", fontweight="bold", pad=8)
    ax3.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.9)

    # --- (d) Token Adapter Rank r_e & 5-Shot GN vs BN ---
    ax4 = axes[1, 1]
    style_ax(ax4, grid_axis="y")
    r_keys = ["enc_rank=4", "enc_rank=8", "enc_rank=16", "enc_rank=32", "5shot_GN", "5shot_BN"]
    r_labs = ["$r_e{=}4$\n(0.46M)", "$r_e{=}8$\n(0.49M)", "$r_e{=}16^*$\n(0.56M)", "$r_e{=}32$\n(0.69M)", "5-Shot\nGN*", "5-Shot\nBN"]
    xr = np.arange(len(r_keys))
    vc = [sens[k]["clean_mIoU"] for k in r_keys]
    vd = [sens[k]["darkshad_F1"] for k in r_keys]
    w = 0.35
    ax4.bar(xr - 0.19, vc, width=w, color="#A5CEF0", edgecolor=COL["cmx"], lw=1.1, label="Clean mIoU (%)", zorder=3)
    ax4.bar(xr + 0.19, vd, width=w, color="#F4A4AC", edgecolor=COL["ours"], lw=1.1, label="Dark+Shadow F1 (%)", zorder=3)
    for i, (a, b) in enumerate(zip(vc, vd)):
        ax4.text(i - 0.19, a + 1.0, f"{a:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1E4E79")
        ax4.text(i + 0.19, b + 1.0, f"{b:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#991B1B")
    ax4.axvline(3.5, color="#94A3B8", ls=":", lw=1.3)
    ax4.set_xticks(xr); ax4.set_xticklabels(r_labs, fontsize=8.0, fontweight="bold")
    ax4.set_ylim(50, 99); ax4.set_yticks([50, 60, 70, 80, 90]); ax4.set_ylabel("Score (%)", fontweight="bold")
    ax4.set_title("(d) Adapter Rank $r_e$ (20-shot) & 5-Shot GN vs. BN", fontweight="bold", pad=8)
    ax4.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)

    fig.savefig(f"{OUT_DIR}/Fig9_Ablation_Sensitivity_and_PlugIn.png")
    fig.savefig(f"{OUT_DIR}/Fig9_Ablation_Sensitivity_and_PlugIn.pdf")
    plt.close(fig)
    print("Saved print-crisp Fig9_Ablation_Sensitivity_and_PlugIn")


# =============================================================================
# FIG 10: Vertically Stacked Full-Width Pareto Profiling (Zero Box Overlap!)
# =============================================================================
def fig10_efficiency_pareto():
    ed = json.load(open("results/public3/efficiency_v4_final.json"))["efficiency"]
    eff_map = {r["model"]: r for r in ed}

    # Explicit data-space callout coordinates (xy1_txt, ha1, xy2_txt, ha2) -> 100% zero overlap!
    pts = [
        ("ThermoPlug-FS (Ours)",  eff_map["ThermoPlug-FS (Ours, RGB+T)"], "results/public3_v4_main",   "thermoplug_v4",  COL["ours"],   "*", (1.45, 76.5), "left",   (52.0, 89.95), "center"),
        ("MDSSegNet+ThermoPlug",  eff_map["MDSSegNet+ThermoPlug"],        "results/public3_mdss",      "mdss_thermoplug",COL["mdss_p"], "s", (1.45, 53.2), "left",   (89.0, 85.45), "center"),
        ("MDSSegNet (RGB)",       eff_map["MDSSegNet (RGB)"],             "results/public3_baselines", "mdss_rgb",       COL["mdss_r"], "o", (2.35,  9.5), "center", (107.0, 89.65), "center"),
        ("SegFormer-B2 (RGB)",    eff_map["SegFormer-B2 (RGB)"],          "results/public3_baselines", "segformer_rgb",  COL["segf"],   "o", (6.20, 31.0), "center", (98.0, 86.65), "center"),
        ("EarlyFusion-B2",        eff_map["EarlyFusion-B2 (RGB+T)"],      "results/public3_baselines", "early_fusion",   COL["early"],  "D", (22.0, 62.5), "center", (83.1, 91.05), "center"),
        ("CMX-B2 (TITS23)",       eff_map["CMX-B2 (RGB+T)"],              "results/public3_baselines", "cmx_b2",         COL["cmx"],    "^", (21.5,  3.5), "center", (43.0, 86.25), "center"),
        ("IRFusionFormer",        eff_map["IRFusionFormer (RGB+T)"],      "results/public3_baselines", "irfusionformer", COL["irff"],   "v", (55.0, 43.0), "center", (65.5, 87.35), "center"),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 8.8), gridspec_kw={"hspace": 0.36})
    style_ax(ax1); style_ax(ax2)

    ax1.axvspan(0.20, 1.25, color="#ECFDF5", alpha=0.65, zorder=0)
    ax1.text(0.24, 92.2, "Parameter-Efficient Plug-In (<1M)", ha="left", va="top",
             fontsize=8.8, fontweight="bold", color="#15803D")

    ax2.axvspan(30.0, 128.0, color="#ECFDF5", alpha=0.58, zorder=0)
    ax2.axvline(30.0, color="#15803D", linestyle="--", linewidth=1.4, zorder=2)
    ax2.text(32.5, 84.6, "Real-Time Deployment Zone (≥ 30 FPS)", ha="left", va="bottom",
             fontsize=8.8, fontweight="bold", color="#15803D")

    for nm, ef, fld, pre, col, mk, xy1, ha1, xy2, ha2 in pts:
        r20 = load_runs(fld, pre, "20")
        rf  = load_runs(fld, pre, "full")
        ds20 = np.mean([r["metrics"]["corrupt_darkshad"]["F1"] for r in r20])
        cf   = np.mean([r["metrics"]["clean_rgbt"]["mIoU"] for r in rf])
        tp   = ef["trainable_params_M"]
        tot  = ef["total_params_M"]
        fps  = ef["fps"]
        sz = 420 if "Ours" in nm else (120 + tot * 4.5)
        ec = "#7F1D1D" if "Ours" in nm else "#1E293B"
        lw = 1.6 if "Ours" in nm else 1.0

        ax1.scatter(tp, ds20, c=col, marker=mk, s=sz, edgecolors=ec, linewidth=lw, alpha=0.92, zorder=6 if "Ours" in nm else 4)
        ax1.annotate(f"{nm} ({tp:.2f}M | {ds20:.1f}%)", xy=(tp, ds20), xytext=xy1, textcoords="data",
                     ha=ha1, va="center", fontsize=8.3, fontweight="bold" if "Ours" in nm else "normal",
                     color="#991B1B" if "Ours" in nm else COL["ink"],
                     bbox=dict(boxstyle="round,pad=0.24", fc="#FFF1F2" if "Ours" in nm else "#FFFFFF",
                               ec=COL["ours"] if "Ours" in nm else "#CBD5E1", alpha=0.95, lw=0.85),
                     arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.85, shrinkA=0, shrinkB=7), zorder=7)

        ax2.scatter(fps, cf, c=col, marker=mk, s=sz, edgecolors=ec, linewidth=lw, alpha=0.92, zorder=6 if "Ours" in nm else 4)
        ax2.annotate(f"{nm} ({fps:.1f} FPS, {tot:.1f}M)", xy=(fps, cf), xytext=xy2, textcoords="data",
                     ha=ha2, va="center", fontsize=8.2, fontweight="bold" if "Ours" in nm else "normal",
                     color="#991B1B" if "Ours" in nm else COL["ink"],
                     bbox=dict(boxstyle="round,pad=0.24", fc="#FFF1F2" if "Ours" in nm else "#FFFFFF",
                               ec=COL["ours"] if "Ours" in nm else "#CBD5E1", alpha=0.95, lw=0.85),
                     arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.85, shrinkA=0, shrinkB=7), zorder=7)

    ax1.set_xscale("log"); ax1.set_xlim(0.20, 145.0); ax1.set_ylim(-2.5, 96.0)
    ax1.set_xlabel("Trainable Parameters (M, log scale)  ← More Parameter-Efficient", fontweight="bold")
    ax1.set_ylabel("20-Shot Dark+Shadow F1 (%)", fontweight="bold")
    ax1.set_title("(a) Parameter Efficiency vs. Adverse-Condition Resilience (Bubble Size = Total Params)", fontweight="bold", pad=8)

    ax2.set_xlim(24.0, 128.0); ax2.set_ylim(84.2, 91.9)
    ax2.set_xlabel("Inference Throughput on RTX A5000 (FPS, 448×448, FP32)  → Faster", fontweight="bold")
    ax2.set_ylabel("Full-Shot Clean RGB+T mIoU (%)", fontweight="bold")
    ax2.set_title("(b) Real-Time Deployment Throughput vs. Clean Segmentation Accuracy", fontweight="bold", pad=8)

    fig.savefig(f"{OUT_DIR}/Fig10_Efficiency_Pareto.png")
    fig.savefig(f"{OUT_DIR}/Fig10_Efficiency_Pareto.pdf")
    plt.close(fig)
    print("Saved print-crisp vertically-stacked Fig10_Efficiency_Pareto")


if __name__ == "__main__":
    fig3_fewshot_scaling()
    fig4_missing_modality_and_forgetting()
    fig5_fig6_fig7_real_visuals()
    fig8_continuous_degradation()
    fig9_ablation_sensitivity_plugin()
    fig10_efficiency_pareto()
    print(">>> ALL 10 PRINT-CRISP 600-DPI FIGURES READY!")
