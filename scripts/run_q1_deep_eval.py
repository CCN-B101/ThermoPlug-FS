import os, sys, time, json, random
import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from skimage.morphology import skeletonize
import onnxruntime as ort

sys.path.insert(0, ".")
from models.thermoplug_v4 import ThermoPlugFSFinal
from models.baselines_rgbt import CMXB2, IRFusionFormerBaseline, EarlyFusionB2
from models.mdss_thermoplug import MDSSegNetThermoPlug
from datasets.rgbt_dataset import IMAGENET_MEAN, IMAGENET_STD

OUT_DIR = "./results/public3_q1_extra"
os.makedirs(OUT_DIR, exist_ok=True)


def norm_t(u8, device):
    x = (u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)


def compute_cldice_single(pred_bin, gt_bin):
    """Exact topological centerline Dice (clDice) using skimage morphological skeletonization."""
    p = pred_bin.astype(bool)
    g = gt_bin.astype(bool)
    if g.sum() == 0:
        return 1.0 if p.sum() == 0 else 0.0
    if p.sum() == 0:
        return 0.0
    skel_p = skeletonize(p)
    skel_g = skeletonize(g)
    tprec = (skel_p & g).sum() / (skel_p.sum() + 1e-6)
    tsens = (skel_g & p).sum() / (skel_g.sum() + 1e-6)
    return float(2.0 * tprec * tsens / (tprec + tsens + 1e-6))


def compute_boundary_f1_single(pred_bin, gt_bin, tol=2):
    """2-pixel tolerance Boundary F1-score (BF-score)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    p_u8 = pred_bin.astype(np.uint8)
    g_u8 = gt_bin.astype(np.uint8)
    p_bnd = p_u8 - cv2.erode(p_u8, k)
    g_bnd = g_u8 - cv2.erode(g_u8, k)
    if g_bnd.sum() == 0:
        return 1.0 if p_bnd.sum() == 0 else 0.0
    if p_bnd.sum() == 0:
        return 0.0
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    p_dil = cv2.dilate(p_bnd, kd) > 0
    g_dil = cv2.dilate(g_bnd, kd) > 0
    prec = (p_bnd.astype(bool) & g_dil).sum() / (p_bnd.sum() + 1e-6)
    rec  = (g_bnd.astype(bool) & p_dil).sum() / (g_bnd.sum() + 1e-6)
    return float(2.0 * prec * rec / (prec + rec + 1e-6))


def apply_lowlight_gamma(rgb, gamma):
    if gamma <= 1.01:
        return rgb.copy()
    x = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    scale = max(0.28, 1.0 - 0.16 * (gamma - 1.0))
    y = np.power(x, gamma) * scale
    return np.clip(y * 255.0, 0, 255).astype(np.uint8)


def apply_cast_shadow(rgb, opacity, seed):
    if opacity <= 0.01:
        return rgb.copy()
    rng = np.random.RandomState(seed)
    H, W = rgb.shape[:2]
    mask = np.zeros((H, W), dtype=np.float32)
    pts = np.array([
        [rng.randint(0, W // 3), rng.randint(0, H // 3)],
        [rng.randint(2 * W // 3, W), rng.randint(0, H // 3)],
        [rng.randint(2 * W // 3, W), rng.randint(2 * H // 3, H)],
        [rng.randint(0, W // 3), rng.randint(2 * H // 3, H)],
    ], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 1.0)
    mask = cv2.GaussianBlur(mask, (41, 41), 15)
    out = rgb.astype(np.float32) * (1.0 - opacity * mask[:, :, None])
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_oil_clutter(rgb, n_stains, seed):
    if n_stains <= 0:
        return rgb.copy()
    rng = np.random.RandomState(seed)
    H, W = rgb.shape[:2]
    out = rgb.astype(np.float32)
    for _ in range(n_stains):
        cx, cy = rng.randint(40, W - 40), rng.randint(40, H - 40)
        ax1, ax2 = rng.randint(28, 85), rng.randint(6, 20)
        ang = rng.randint(0, 180)
        m = np.zeros((H, W), dtype=np.float32)
        cv2.ellipse(m, (cx, cy), (ax1, ax2), ang, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (15, 15), 5)
        out = out * (1.0 - 0.72 * m[:, :, None])
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_thermal_noise(ir, sigma, seed):
    if sigma <= 0.01:
        return ir.copy()
    rng = np.random.RandomState(seed)
    noise = rng.normal(0.0, sigma, size=ir.shape).astype(np.float32)
    return np.clip(ir.astype(np.float32) + noise, 0, 255).astype(np.uint8)


@torch.no_grad()
def run_degradation_and_topology(device):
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

    m_ef = EarlyFusionB2(stage1_ckpt=s1).to(device)
    m_ef.load_state_dict(torch.load("checkpoints/stage2_public3/early_fusion_20shot_s0.pth", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    m_ef.eval()

    m_mp = MDSSegNetThermoPlug(mdss_ckpt="checkpoints/stage1_mdss_public3/best_mdss_foundation.pth").to(device)
    m_mp.load_state_dict(torch.load("checkpoints/stage2_public3/mdss_thermoplug_20shot_s0.pth", map_location="cpu", weights_only=False)["state_dict"], strict=False)
    m_mp.eval()

    models = {
        "ThermoPlug-FS (Ours)": lambda r, t: m_ours(r, t),
        "MDSSegNet+ThermoPlug": lambda r, t: m_mp(r, t),
        "EarlyFusion-B2":       lambda r, t: m_ef(r, t),
        "CMX-B2":               lambda r, t: m_cmx(r, t),
        "IRFusionFormer":       lambda r, t: m_irff(r, t),
        "0-Shot Stage-1 RGB":   lambda r, t: m_ours(r, None),
    }

    # Preload 90 test images at 448x448
    cache = []
    for idx, it in enumerate(test_items):
        rgb = cv2.resize(cv2.cvtColor(cv2.imread(it["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
        ir  = cv2.resize(cv2.cvtColor(cv2.imread(it["ir"],  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
        gt  = cv2.resize((cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
        cache.append((idx, rgb, ir, gt, it["fg_ratio"], it["mean_luma"]))

    # --- 1. Topology (clDice), Boundary F1, Crack IoU, & Stratified Luminance/Thickness ---
    lumas = [c[5] for c in cache]
    l_q1, l_q2 = np.percentile(lumas, [33.3, 66.7])
    fgs = [c[4] for c in cache]
    f_q1, f_q2 = np.percentile(fgs, [33.3, 66.7])

    topo_results = {}
    for mname, fn in models.items():
        tp = fp = fn_cnt = tn = 0
        cl_list, bf_list = [], []
        strata = {k: [0, 0, 0, 0] for k in ["Dark", "Medium_Luma", "Bright", "Thin_Crack", "Mid_Crack", "Thick_Crack"]}
        for idx, rgb, ir, gt, fg_r, luma in cache:
            pred = (torch.sigmoid(fn(norm_t(rgb, device), norm_t(ir, device)))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
            _tp = int(((pred == 1) & (gt == 1)).sum())
            _fp = int(((pred == 1) & (gt == 0)).sum())
            _fn = int(((pred == 0) & (gt == 1)).sum())
            _tn = int(((pred == 0) & (gt == 0)).sum())
            tp += _tp; fp += _fp; fn_cnt += _fn; tn += _tn
            cl_list.append(compute_cldice_single(pred, gt))
            bf_list.append(compute_boundary_f1_single(pred, gt, tol=2))
            lk = "Dark" if luma <= l_q1 else ("Medium_Luma" if luma <= l_q2 else "Bright")
            fk = "Thin_Crack" if fg_r <= f_q1 else ("Mid_Crack" if fg_r <= f_q2 else "Thick_Crack")
            for k in (lk, fk):
                strata[k][0] += _tp; strata[k][1] += _fp; strata[k][2] += _fn; strata[k][3] += _tn

        def calc_m(a, b, c, d):
            iou1 = a / (a + b + c + 1e-6)
            iou0 = d / (d + b + c + 1e-6)
            f1 = 2 * a / (2 * a + b + c + 1e-6)
            return round(0.5 * (iou0 + iou1) * 100, 2), round(iou1 * 100, 2), round(f1 * 100, 2)

        miou, ciou, f1 = calc_m(tp, fp, fn_cnt, tn)
        prec = round(tp / (tp + fp + 1e-6) * 100, 2)
        rec = round(tp / (tp + fn_cnt + 1e-6) * 100, 2)
        topo_results[mname] = {
            "mIoU": miou, "Crack_IoU": ciou, "F1": f1, "Prec": prec, "Rec": rec,
            "clDice": round(float(np.mean(cl_list)) * 100, 2),
            "BF2px": round(float(np.mean(bf_list)) * 100, 2),
            "strata_mIoU": {k: calc_m(*v)[0] for k, v in strata.items()},
            "strata_F1":   {k: calc_m(*v)[2] for k, v in strata.items()},
        }
        print(f"[TOPO] {mname:22s}: mIoU={miou:.2f} | CrackIoU={ciou:.2f} | clDice={topo_results[mname]['clDice']:.2f} | BF2={topo_results[mname]['BF2px']:.2f}", flush=True)

    # --- 2. Four Progressive Continuous Degradation Suites (5 levels each!) ---
    suites = {
        "lowlight_gamma": [1.0, 1.8, 2.6, 3.4, 4.2],
        "shadow_opacity": [0.0, 0.25, 0.50, 0.75, 0.90],
        "oil_stains":     [0, 2, 4, 6, 8],
        "thermal_noise":  [0, 10, 20, 30, 40],
    }
    deg_curves = {s: {m: [] for m in models} for s in suites}

    for sname, levels in suites.items():
        for lv in levels:
            for mname, fn in models.items():
                tp = fp = fn_cnt = tn = 0
                for idx, rgb, ir, gt, _, _ in cache:
                    if sname == "lowlight_gamma":
                        r_in, t_in = apply_lowlight_gamma(rgb, lv), ir
                    elif sname == "shadow_opacity":
                        r_in, t_in = apply_cast_shadow(rgb, lv, 7000 + idx), ir
                    elif sname == "oil_stains":
                        r_in, t_in = apply_oil_clutter(rgb, lv, 8000 + idx), ir
                    else:
                        r_in, t_in = rgb, apply_thermal_noise(ir, lv, 9000 + idx)
                    pred = (torch.sigmoid(fn(norm_t(r_in, device), norm_t(t_in, device)))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
                    tp += int(((pred == 1) & (gt == 1)).sum())
                    fp += int(((pred == 1) & (gt == 0)).sum())
                    fn_cnt += int(((pred == 0) & (gt == 1)).sum())
                    tn += int(((pred == 0) & (gt == 0)).sum())
                iou1 = tp / (tp + fp + fn_cnt + 1e-6)
                iou0 = tn / (tn + fp + fn_cnt + 1e-6)
                f1 = 2 * tp / (2 * tp + fp + fn_cnt + 1e-6)
                deg_curves[sname][mname].append({
                    "level": lv,
                    "mIoU": round(0.5 * (iou0 + iou1) * 100, 2),
                    "F1": round(f1 * 100, 2),
                })
        print(f"[SUITE DONE] {sname}", flush=True)

    json.dump({"topology_and_strata": topo_results, "degradation_curves": deg_curves},
              open(os.path.join(OUT_DIR, "topology_and_degradation.json"), "w"), indent=2)


def run_onnx_cpu_benchmark():
    """Real PyTorch -> ONNX opset 14 export & ONNX Runtime CPU 1-thread / 4-thread benchmark."""
    s1 = "checkpoints/stage1_rgb_public3/best_rgb_foundation.pth"
    mit = "checkpoints/pretrained/mit_b2_20220624-66e8bf70.pth"
    onnx_dir = "./results/onnx_bench"
    os.makedirs(onnx_dir, exist_ok=True)

    class WrapRGBT(nn.Module):
        def __init__(self, net): super().__init__(); self.net = net
        def forward(self, rgb, ir): return self.net(rgb, ir)

    class WrapRGBOnly(nn.Module):
        def __init__(self, net): super().__init__(); self.net = net
        def forward(self, rgb): return self.net(rgb, None)

    m_ours = ThermoPlugFSFinal(rgb_foundation_ckpt=s1).cpu().eval()
    m_ours.load_state_dict(torch.load("checkpoints/stage2_v4_final/thermoplug_v4_20shot_s0.pth", map_location="cpu", weights_only=False)["state_dict"], strict=False)

    m_mp = MDSSegNetThermoPlug(mdss_ckpt="checkpoints/stage1_mdss_public3/best_mdss_foundation.pth").cpu().eval()
    m_mp.load_state_dict(torch.load("checkpoints/stage2_public3/mdss_thermoplug_20shot_s0.pth", map_location="cpu", weights_only=False)["state_dict"], strict=False)

    m_cmx = CMXB2(imagenet_ckpt=mit, stage1_ckpt=None).cpu().eval()
    m_cmx.load_state_dict(torch.load("checkpoints/stage2_public3/cmx_b2_20shot_s0.pth", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    m_irff = IRFusionFormerBaseline(imagenet_ckpt=mit, stage1_ckpt=None).cpu().eval()
    m_irff.load_state_dict(torch.load("checkpoints/stage2_public3/irfusionformer_20shot_s0.pth", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    torch.manual_seed(42)
    x_rgb = torch.randn(1, 3, 448, 448)
    x_ir  = torch.randn(1, 3, 448, 448)

    configs = [
        ("ThermoPlug-FS (RGB+T)",    WrapRGBT(m_ours),    (x_rgb, x_ir), ["rgb", "ir"],  "thermoplug_rgbt.onnx"),
        ("ThermoPlug-FS (RGB-only)", WrapRGBOnly(m_ours), (x_rgb,),      ["rgb"],        "thermoplug_rgbonly.onnx"),
        ("MDSSegNet+ThermoPlug",     WrapRGBT(m_mp),      (x_rgb, x_ir), ["rgb", "ir"],  "mdss_thermoplug.onnx"),
        ("CMX-B2 (TITS23)",          WrapRGBT(m_cmx),     (x_rgb, x_ir), ["rgb", "ir"],  "cmx_b2.onnx"),
        ("IRFusionFormer",           WrapRGBT(m_irff),    (x_rgb, x_ir), ["rgb", "ir"],  "irfusionformer.onnx"),
    ]

    rows = []
    for name, mod, inputs, in_names, fname in configs:
        fpath = os.path.join(onnx_dir, fname)
        with torch.no_grad():
            pt_out = mod(*inputs).numpy()
            torch.onnx.export(mod, inputs, fpath, input_names=in_names, output_names=["logits"],
                              opset_version=14, do_constant_folding=True)
        size_mb = os.path.getsize(fpath) / (1024 * 1024)
        ort_inputs = {n: t.numpy() for n, t in zip(in_names, inputs)}
        rec = {"model": name, "onnx_size_MB": round(size_mb, 2)}

        for n_th in [1, 4]:
            so = ort.SessionOptions()
            so.intra_op_num_threads = n_th
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(fpath, sess_options=so, providers=["CPUExecutionProvider"])
            # warm-up
            for _ in range(3):
                out_ort = sess.run(None, ort_inputs)[0]
            max_diff = float(np.max(np.abs(pt_out - out_ort)))
            n_runs = 10
            t0 = time.perf_counter()
            for _ in range(n_runs):
                sess.run(None, ort_inputs)
            dt_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
            rec[f"lat_{n_th}t_ms"] = round(dt_ms, 1)
            rec[f"fps_{n_th}t"] = round(1000.0 / dt_ms, 2)
            rec["max_abs_diff"] = float(f"{max_diff:.2e}")
        rows.append(rec)
        print(f"[ONNX] {name:26s}: {size_mb:6.1f} MB | 1T={rec['lat_1t_ms']:6.1f}ms ({rec['fps_1t']:.2f} FPS) | "
              f"4T={rec['lat_4t_ms']:6.1f}ms ({rec['fps_4t']:.2f} FPS) | diff={rec['max_abs_diff']:.2e}", flush=True)

    json.dump(rows, open(os.path.join(OUT_DIR, "onnx_cpu_benchmark.json"), "w"), indent=2)


def aggregate_ci_and_sensitivity():
    """Compute exact 5-seed 95% CI, paired t-tests, and 3-seed sensitivity summary table."""
    def load_arr(fld, pre, shot, mode, metric, seeds=(0,1,2,3,4)):
        vals = []
        for s in seeds:
            p = os.path.join(fld, f"{pre}_{shot}shot_s{s}.json")
            if os.path.exists(p):
                vals.append(json.load(open(p))["metrics"][mode][metric])
        return np.array(vals, dtype=float)

    t_crit_5 = 2.776445  # Student-t 95% CI for df=4
    ci_table = {}
    baselines = [
        ("ThermoPlug-FS (Ours)",  "results/public3_v4_main",   "thermoplug_v4"),
        ("MDSSegNet+ThermoPlug",  "results/public3_mdss",      "mdss_thermoplug"),
        ("EarlyFusion-B2",        "results/public3_baselines", "early_fusion"),
        ("Full-FT RGB-T",         "results/public3_baselines", "full_ft"),
        ("CMX-B2 (TITS23)",       "results/public3_baselines", "cmx_b2"),
        ("IRFusionFormer",        "results/public3_baselines", "irfusionformer"),
        ("Hardware Fusion50",     "results/public3_baselines", "fusion50"),
        ("SegFormer-B2 (RGB)",    "results/public3_baselines", "segformer_rgb"),
        ("MDSSegNet (RGB)",       "results/public3_baselines", "mdss_rgb"),
    ]
    for shot in ["5", "20", "full"]:
        ci_table[shot] = {}
        ours_clean = load_arr("results/public3_v4_main", "thermoplug_v4", shot, "clean_rgbt", "mIoU")
        ours_ds    = load_arr("results/public3_v4_main", "thermoplug_v4", shot, "corrupt_darkshad", "F1")
        ours_oil   = load_arr("results/public3_v4_main", "thermoplug_v4", shot, "corrupt_oil", "F1")
        for nm, fld, pre in baselines:
            ac = load_arr(fld, pre, shot, "clean_rgbt", "mIoU")
            ad = load_arr(fld, pre, shot, "corrupt_darkshad", "F1")
            ao = load_arr(fld, pre, shot, "corrupt_oil", "F1")
            def ci_str(arr):
                m = arr.mean(); sd = arr.std(ddof=1); hw = t_crit_5 * sd / np.sqrt(len(arr))
                return {"mean": round(m, 2), "sd": round(sd, 2), "ci_lo": round(m - hw, 2), "ci_hi": round(m + hw, 2)}
            rec = {"clean_mIoU": ci_str(ac), "darkshad_F1": ci_str(ad), "oil_F1": ci_str(ao)}
            if nm != "ThermoPlug-FS (Ours)":
                rec["p_clean"] = float(f"{stats.ttest_rel(ours_clean, ac).pvalue:.5f}")
                rec["p_darkshad"] = float(f"{stats.ttest_rel(ours_ds, ad).pvalue:.6f}")
                rec["p_oil"] = float(f"{stats.ttest_rel(ours_oil, ao).pvalue:.6f}")
            ci_table[shot][nm] = rec

    # Sensitivity summary (3 seeds: 0,1,2)
    sens_specs = [
        # Token Adapter Rank r_e (20-shot)
        ("enc_rank=4",  "results/public3_sensitivity", "enc_r4",   "20"),
        ("enc_rank=8",  "results/public3_sensitivity", "enc_r8",   "20"),
        ("enc_rank=16", "results/public3_v4_main",     "thermoplug_v4", "20"),
        ("enc_rank=32", "results/public3_sensitivity", "enc_r32",  "20"),
        # Degradation Dropout weight lambda_deg (20-shot)
        ("lam_deg=0.0", "results/public3_v4_ablation", "thermoplug_v4_wo_deg_dropout", "20"),
        ("lam_deg=0.2", "results/public3_sensitivity", "lam_0p2",  "20"),
        ("lam_deg=0.4", "results/public3_sensitivity", "lam_0p4",  "20"),
        ("lam_deg=0.6", "results/public3_v4_main",     "thermoplug_v4", "20"),
        ("lam_deg=1.0", "results/public3_sensitivity", "lam_1p0",  "20"),
        # ASDF Low-Rank r (20-shot)
        ("asdf_r=16",   "results/public3_sensitivity", "asdf_r16", "20"),
        ("asdf_r=32",   "results/public3_v4_main",     "thermoplug_v4", "20"),
        ("asdf_r=64",   "results/public3_sensitivity", "asdf_r64", "20"),
        # 5-shot GroupNorm vs BatchNorm
        ("5shot_GN",    "results/public3_v4_main",     "thermoplug_v4", "5"),
        ("5shot_BN",    "results/public3_sensitivity", "bn_instead_gn", "5"),
    ]
    sens_out = {}
    for label, fld, pre, sh in sens_specs:
        c = load_arr(fld, pre, sh, "clean_rgbt", "mIoU", seeds=(0,1,2))
        t = load_arr(fld, pre, sh, "t_only", "F1", seeds=(0,1,2))
        d = load_arr(fld, pre, sh, "corrupt_darkshad", "F1", seeds=(0,1,2))
        o = load_arr(fld, pre, sh, "corrupt_oil", "F1", seeds=(0,1,2))
        p0 = os.path.join(fld, f"{pre}_{sh}shot_s0.json")
        tp_m = json.load(open(p0)).get("trainable_params_M", 0.56) if os.path.exists(p0) else 0.56
        sens_out[label] = {
            "trainable_M": tp_m,
            "clean_mIoU": round(float(c.mean()), 2), "clean_sd": round(float(c.std(ddof=1)), 2),
            "t_only_F1":  round(float(t.mean()), 2),
            "darkshad_F1":round(float(d.mean()), 2),
            "oil_F1":     round(float(o.mean()), 2),
        }
        print(f"[SENS] {label:12s} ({tp_m:.2f}M): Clean={sens_out[label]['clean_mIoU']:.2f}±{sens_out[label]['clean_sd']:.2f} | "
              f"T={sens_out[label]['t_only_F1']:.2f} | DS={sens_out[label]['darkshad_F1']:.2f} | Oil={sens_out[label]['oil_F1']:.2f}")

    json.dump({"ci_and_pvalues": ci_table, "sensitivity": sens_out},
              open(os.path.join(OUT_DIR, "ci_and_sensitivity.json"), "w"), indent=2)


if __name__ == "__main__":
    device = torch.device("cuda:0")
    run_degradation_and_topology(device)
    run_onnx_cpu_benchmark()
    aggregate_ci_and_sensitivity()
    print(">>> ALL Q1 DEEP EVALUATIONS COMPLETE!", flush=True)
