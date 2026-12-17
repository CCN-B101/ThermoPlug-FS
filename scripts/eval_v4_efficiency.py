import os, sys, json
from pathlib import Path
import cv2, numpy as np, torch

sys.path.insert(0, ".")
from models.thermoplug_v4 import ThermoPlugFSFinal
from scripts.eval_efficiency_and_mcs2 import profile_model
from datasets.rgbt_dataset import IMAGENET_MEAN, IMAGENET_STD
from scripts.train_stage2_rgbt import compute_metrics_from_conf


def main():
    base = json.load(open("results/public3/efficiency_and_mcs2.json"))
    v4_rt = profile_model("ThermoPlug-FS (Ours, RGB+T)", ThermoPlugFSFinal(), is_rgbt=True)
    v4_r  = profile_model("ThermoPlug-FS (Ours, RGB-only)", ThermoPlugFSFinal(), is_rgbt=False)
    eff = [v4_rt, v4_r] + [x for x in base["efficiency"] if not x["model"].startswith("ThermoPlug-FS")]

    device = "cuda:0"
    mcs = Path("datasets/raw_repos/mcs2-dataset/dataset")
    stems = sorted([f.stem for f in (mcs / "RGB/images").iterdir() if f.is_file()])
    s1 = "checkpoints/stage1_rgb_public3/best_rgb_foundation.pth"

    def norm_t(u8):
        x = (u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)

    mcs2_res = dict(base.get("mcs2_cross_material", {}))
    for sh in ["20", "full"]:
        cp = f"checkpoints/stage2_v4_final/thermoplug_v4_{sh}shot_s0.pth"
        if not os.path.exists(cp):
            continue
        m = ThermoPlugFSFinal(rgb_foundation_ckpt=s1).to(device)
        m.load_state_dict(torch.load(cp, map_location="cpu", weights_only=False)["state_dict"], strict=False)
        m.eval()
        tp_rt = fp_rt = fn_rt = tn_rt = 0.0
        tp_r = fp_r = fn_r = tn_r = 0.0
        with torch.no_grad():
            for st in stems:
                rgb = cv2.resize(cv2.cvtColor(cv2.imread(str(mcs / "RGB/images" / f"{st}.png"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
                ir  = cv2.resize(cv2.cvtColor(cv2.imread(str(mcs / "Thermal/images" / f"{st}.jpg"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (448, 448))
                msk = cv2.resize((cv2.imread(str(mcs / "RGB/masks" / f"{st}.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
                r_t, i_t = norm_t(rgb), norm_t(ir)
                m_t = torch.from_numpy(msk).float().view(1, 1, 448, 448).to(device)
                with torch.amp.autocast("cuda"):
                    p_rt = (torch.sigmoid(m(r_t, i_t)) >= 0.5).float()
                    p_r  = (torch.sigmoid(m(r_t, None)) >= 0.5).float()
                tp_rt += (p_rt * m_t).sum().item(); fp_rt += (p_rt * (1 - m_t)).sum().item()
                fn_rt += ((1 - p_rt) * m_t).sum().item(); tn_rt += ((1 - p_rt) * (1 - m_t)).sum().item()
                tp_r += (p_r * m_t).sum().item(); fp_r += (p_r * (1 - m_t)).sum().item()
                fn_r += ((1 - p_r) * m_t).sum().item(); tn_r += ((1 - p_r) * (1 - m_t)).sum().item()
        mcs2_res[f"ThermoPlug-FS-v4 ({sh}shot IRT->MCS2)"] = {
            "RGBT": compute_metrics_from_conf(tp_rt, fp_rt, fn_rt, tn_rt),
            "RGB_only": compute_metrics_from_conf(tp_r, fp_r, fn_r, tn_r),
        }

    out = {"efficiency": eff, "mcs2_cross_material": mcs2_res}
    json.dump(out, open("results/public3/efficiency_v4_final.json", "w"), indent=2)
    print("Saved results/public3/efficiency_v4_final.json")
    for r in eff:
        print(f"  {r['model']:32s}: Total={r['total_params_M']:5.2f}M, Train={r['trainable_params_M']:5.2f}M ({r['trainable_pct']:5.1f}%), GFLOPs={r['gflops']}, Lat={r['latency_ms']:.2f}ms, FPS={r['fps']:.1f}")


if __name__ == "__main__":
    main()
