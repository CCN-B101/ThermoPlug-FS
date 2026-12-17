import os, glob, json, math
import numpy as np
from scipy import stats

RES_DIR = "results/public3_v5_formal"


def load_group(prefix, shot, seeds):
    items = []
    for s in seeds:
        if shot == "official382_66":
            p = os.path.join(RES_DIR, f"{prefix}_official382_66_s{s}.json")
        else:
            p = os.path.join(RES_DIR, f"{prefix}_{shot}shot_s{s}.json")
        if os.path.exists(p):
            items.append(json.load(open(p)))
    return items


def mean_sd(vals):
    if not vals:
        return None, None
    arr = np.array(vals, dtype=float)
    m = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return round(m, 2), round(sd, 2)


def summarize_runs(items):
    if not items:
        return None
    out = {
        "n": len(items),
        "trainable_M": items[0]["trainable_M"],
        "total_M": items[0]["total_M"],
    }
    for mode in ["clean_rgbt", "dark_subset_rgbt", "rgb_only", "t_only", "corrupt_darkshad", "corrupt_oil"]:
        for met in ["mIoU", "F1"]:
            m, sd = mean_sd([r["metrics"][mode][met] for r in items])
            out[f"{mode}_{met}"] = [m, sd]
    for ek in ["BF2px", "ood_fog_F1", "ood_glare_F1", "ood_jpeg_noise_F1", "ood_mean_F1"]:
        m, sd = mean_sd([r["extra"][ek] for r in items])
        out[ek] = [m, sd]
    # 95% CI on Clean mIoU
    arr = np.array([r["metrics"]["clean_rgbt"]["mIoU"] for r in items], dtype=float)
    if len(arr) > 1:
        se = arr.std(ddof=1) / math.sqrt(len(arr))
        tcrit = float(stats.t.ppf(0.975, df=len(arr) - 1))
        out["clean_mIoU_ci95"] = [round(float(arr.mean() - tcrit * se), 2), round(float(arr.mean() + tcrit * se), 2)]
    for r in items:
        if "source_rgb_retention" in r:
            out["source_rgb_macro_mIoU"] = r["source_rgb_retention"]["Macro_Avg"]["mIoU"]
            out["source_rgb_forgetting_pp"] = round(r["source_rgb_retention"]["Macro_Avg"]["mIoU"] - 84.34, 2)
            break
    return out


def paired_tests_with_holm(ours_items, comp_map, metric_fn):
    raw_p = {}
    eff_d = {}
    ours_v = np.array([metric_fn(r) for r in ours_items], dtype=float)
    for name, items in comp_map.items():
        n = min(len(ours_v), len(items))
        if n < 2:
            continue
        cv = np.array([metric_fn(r) for r in items[:n]], dtype=float)
        diff = ours_v[:n] - cv
        _, pval = stats.ttest_rel(ours_v[:n], cv)
        sd_d = float(diff.std(ddof=1))
        d_val = float(diff.mean() / sd_d) if sd_d > 1e-8 else 0.0
        raw_p[name] = float(pval)
        eff_d[name] = round(d_val, 2)
    # Holm-Bonferroni correction
    sorted_names = sorted(raw_p, key=lambda k: raw_p[k])
    m = len(sorted_names)
    holm_p = {}
    running_max = 0.0
    for idx, nm in enumerate(sorted_names):
        adj = min(1.0, raw_p[nm] * (m - idx))
        running_max = max(running_max, adj)
        holm_p[nm] = round(running_max, 5)
    return {
        nm: {"raw_p": round(raw_p[nm], 5), "holm_p": holm_p[nm], "cohens_d": eff_d[nm]}
        for nm in raw_p
    }


def main():
    summary = {"main_fair": {}, "asdf_ablation_20shot": {}, "official_382_66": {}, "paired_stats_20shot": {}}

    models = [
        ("ThermoPlug-FS v5 (Ours)", "thermoplug_v5_asdf_v2_intra", {"5": range(5), "10": range(5), "20": range(5), "full": range(5)}),
        ("PEAFusion-Style (SymAttn)", "thermoplug_v5_sym_attn_intra", {"5": range(3), "20": range(5), "full": range(3)}),
        ("CMX-B2 (+DegDrop)", "cmx_b2_fair", {"5": range(3), "20": range(5), "full": range(3)}),
        ("IRFusionFormer (+DegDrop)", "irfusionformer_fair", {"5": range(3), "20": range(5), "full": range(3)}),
        ("EarlyFusion-B2 (+DegDrop)", "early_fusion_fair", {"5": range(3), "20": range(5), "full": range(3)}),
        ("Full-FT RGB-T (+DegDrop)", "full_ft_fair", {"20": range(3), "full": [0]}),
    ]

    for label, pre, shot_map in models:
        summary["main_fair"][label] = {}
        for sh, sds in shot_map.items():
            items = load_group(pre, sh, sds)
            summary["main_fair"][label][sh] = summarize_runs(items)

    # Paired stats at 20-shot (5 seeds)
    ours_20 = load_group("thermoplug_v5_asdf_v2_intra", "20", range(5))
    comp_20 = {
        "PEAFusion-Style": load_group("thermoplug_v5_sym_attn_intra", "20", range(5)),
        "CMX-B2 (+DegDrop)": load_group("cmx_b2_fair", "20", range(5)),
        "IRFusionFormer (+DegDrop)": load_group("irfusionformer_fair", "20", range(5)),
        "EarlyFusion-B2 (+DegDrop)": load_group("early_fusion_fair", "20", range(5)),
    }
    summary["paired_stats_20shot"]["clean_mIoU"] = paired_tests_with_holm(ours_20, comp_20, lambda r: r["metrics"]["clean_rgbt"]["mIoU"])
    summary["paired_stats_20shot"]["BF2px"] = paired_tests_with_holm(ours_20, comp_20, lambda r: r["extra"]["BF2px"])
    summary["paired_stats_20shot"]["ood_mean_F1"] = paired_tests_with_holm(ours_20, comp_20, lambda r: r["extra"]["ood_mean_F1"])

    # 6-way ASDF ablation at 20-shot (3 seeds)
    abls = [
        ("Full ASDF v2 (+Intra)", "thermoplug_v5_asdf_v2_intra"),
        ("PEAFusion SymAttn (+Intra)", "thermoplug_v5_sym_attn_intra"),
        ("Additive Fusion (+Intra)", "thermoplug_v5_additive_intra"),
        ("RGB->T Sharpen Only (+Intra)", "thermoplug_v5_rgb2t_only_intra"),
        ("T->RGB Conflict Only (+Intra)", "thermoplug_v5_t2rgb_only_intra"),
        ("w/o Sobel (+Intra)", "thermoplug_v5_asdf_v2_wo_sobel"),
        ("w/o Laplacian (+Intra)", "thermoplug_v5_asdf_v2_wo_laplacian"),
        ("w/o Intra-Stage Injection", "thermoplug_v5_asdf_v2_wo_intra"),
    ]
    for lb, pre in abls:
        summary["asdf_ablation_20shot"][lb] = summarize_runs(load_group(pre, "20", range(3)))

    # Official 382/66 split
    for lb, pre in [
        ("ThermoPlug-FS v5 (Ours)", "thermoplug_v5_asdf_v2_intra"),
        ("CMX-B2 (+DegDrop)", "cmx_b2_fair"),
        ("IRFusionFormer (+DegDrop)", "irfusionformer_fair"),
        ("EarlyFusion-B2 (+DegDrop)", "early_fusion_fair"),
    ]:
        summary["official_382_66"][lb] = summarize_runs(load_group(pre, "official382_66", [0]))

    out_path = os.path.join(RES_DIR, "summary_v5_formal.json")
    json.dump(summary, open(out_path, "w"), indent=2)
    print(f"Saved {out_path}")

    print("\n=== 20-SHOT FAIR COMPARISON (5-Seed Mean ± SD) ===")
    for lb, d in summary["main_fair"].items():
        r = d.get("20")
        if not r: continue
        print(
            f"  {lb:28s} ({r['trainable_M']:5.2f}M) | Clean={r['clean_rgbt_mIoU'][0]:5.2f}±{r['clean_rgbt_mIoU'][1]:.2f} / F1={r['clean_rgbt_F1'][0]:5.2f}±{r['clean_rgbt_F1'][1]:.2f} | "
            f"BF2={r['BF2px'][0]:5.2f}±{r['BF2px'][1]:.2f} | T={r['t_only_F1'][0]:5.2f} | DS={r['corrupt_darkshad_F1'][0]:5.2f} | Oil={r['corrupt_oil_F1'][0]:5.2f} | "
            f"OOD={r['ood_mean_F1'][0]:5.2f} | Forget={r.get('source_rgb_forgetting_pp', 'N/A')}"
        )

    print("\n=== FULL-SHOT FAIR COMPARISON ===")
    for lb, d in summary["main_fair"].items():
        r = d.get("full")
        if not r: continue
        print(
            f"  {lb:28s} | Clean={r['clean_rgbt_mIoU'][0]:5.2f}±{r['clean_rgbt_mIoU'][1]:.2f} / F1={r['clean_rgbt_F1'][0]:5.2f}±{r['clean_rgbt_F1'][1]:.2f} | "
            f"BF2={r['BF2px'][0]:5.2f} | T={r['t_only_F1'][0]:5.2f} | DS={r['corrupt_darkshad_F1'][0]:5.2f} | Oil={r['corrupt_oil_F1'][0]:5.2f} | OOD={r['ood_mean_F1'][0]:5.2f}"
        )

    print("\n=== 6-WAY ASDF ABLATION (20-Shot, 3-Seed) ===")
    for lb, r in summary["asdf_ablation_20shot"].items():
        if not r: continue
        print(
            f"  {lb:30s} | Clean={r['clean_rgbt_mIoU'][0]:5.2f}±{r['clean_rgbt_mIoU'][1]:.2f} | BF2={r['BF2px'][0]:5.2f} | "
            f"T={r['t_only_F1'][0]:5.2f} | DS={r['corrupt_darkshad_F1'][0]:5.2f} | Oil={r['corrupt_oil_F1'][0]:5.2f} | OOD={r['ood_mean_F1'][0]:5.2f}"
        )

    print("\n=== OFFICIAL 382/66 SPLIT ===")
    for lb, r in summary["official_382_66"].items():
        if not r: continue
        print(
            f"  {lb:28s} | Clean={r['clean_rgbt_mIoU'][0]:5.2f} / F1={r['clean_rgbt_F1'][0]:5.2f} | BF2={r['BF2px'][0]:5.2f} | "
            f"T={r['t_only_F1'][0]:5.2f} | DS={r['corrupt_darkshad_F1'][0]:5.2f} | OOD={r['ood_mean_F1'][0]:5.2f}"
        )

    print("\n=== PAIRED T-TEST + HOLM CORRECTION (20-Shot, df=4) ===")
    print(json.dumps(summary["paired_stats_20shot"], indent=2))


if __name__ == "__main__":
    main()
