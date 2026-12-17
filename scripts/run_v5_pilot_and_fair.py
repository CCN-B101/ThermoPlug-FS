import os, sys, time, json, math, random, argparse
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, ".")
from models.thermoplug_v5 import ThermoPlugFSV5
from models.baselines_rgbt import CMXB2, IRFusionFormerBaseline, EarlyFusionB2
from models.thermoplug_fs import ThermoPlugFS
from datasets.rgbt_dataset import RGBTCrackDataset, IMAGENET_MEAN, IMAGENET_STD
from scripts.train_stage2_rgbt import set_seed, bce_dice_loss, frozen_prototype_alignment_loss, evaluate_rgbt_suite
from scripts.run_baselines_rgbt import eval_source_rgb_retention


def compute_bf2px(pred_bin, gt_bin, tol=2):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    p_edge = (pred_bin - cv2.erode(pred_bin, kernel, iterations=1)) > 0
    g_edge = (gt_bin - cv2.erode(gt_bin, kernel, iterations=1)) > 0
    if g_edge.sum() == 0 and p_edge.sum() == 0:
        return 100.0
    if g_edge.sum() == 0 or p_edge.sum() == 0:
        return 0.0
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    g_dil = cv2.dilate(g_edge.astype(np.uint8), dil_k) > 0
    p_dil = cv2.dilate(p_edge.astype(np.uint8), dil_k) > 0
    prec = (p_edge & g_dil).sum() / (p_edge.sum() + 1e-6)
    rec = (g_edge & p_dil).sum() / (g_edge.sum() + 1e-6)
    return float(2 * prec * rec / (prec + rec + 1e-6) * 100.0)


def apply_unseen_ood(rgb_u8, ood_type, seed_idx):
    """Strictly UNSEEN corruptions never sampled in training degradation dropout."""
    rng = np.random.RandomState(90000 + seed_idx)
    img = rgb_u8.astype(np.float32)
    H, W = img.shape[:2]
    if ood_type == "ood_fog":
        # Heavy atmospheric veiling haze + contrast washout (never in training!)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = rng.uniform(0.2 * W, 0.8 * W), rng.uniform(0.2 * H, 0.8 * H)
        dist = np.sqrt(((xx - cx) / W) ** 2 + ((yy - cy) / H) ** 2)
        t_map = np.clip(0.18 + 0.22 * dist, 0.15, 0.45)[..., None]
        airlight = np.array([225.0, 228.0, 232.0], dtype=np.float32)
        out = img * t_map + airlight * (1.0 - t_map)
        return np.clip(out, 0, 255).astype(np.uint8)
    elif ood_type == "ood_glare":
        # Intense wet-pavement specular overexposure glare (never in training!)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = rng.uniform(0.25 * W, 0.75 * W), rng.uniform(0.25 * H, 0.75 * H)
        sigma = rng.uniform(0.22, 0.35) * min(H, W)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))[..., None]
        out = img * 1.35 + 240.0 * blob
        return np.clip(out, 0, 255).astype(np.uint8)
    elif ood_type == "ood_jpeg_noise":
        # Severe camera shot noise + heavy JPEG blocking artifacts (never in training!)
        noisy = np.clip(img + rng.normal(0, 45.0, img.shape), 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(noisy, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 10])
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return rgb_u8


@torch.no_grad()
def eval_bf2px_and_ood(model, test_items, img_size=448, device="cuda:0"):
    model.eval()
    bf_list = []
    ood_modes = ["ood_fog", "ood_glare", "ood_jpeg_noise"]
    ood_stats = {m: [0, 0, 0] for m in ood_modes}  # tp, fp, fn

    def norm_t(u8):
        x = (u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)

    for idx, it in enumerate(test_items):
        rgb = cv2.resize(cv2.cvtColor(cv2.imread(it["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (img_size, img_size))
        ir  = cv2.resize(cv2.cvtColor(cv2.imread(it["ir"],  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (img_size, img_size))
        gt  = cv2.resize((cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8), (img_size, img_size), interpolation=cv2.INTER_NEAREST)

        i_t = norm_t(ir)
        # Clean BF2px
        p_clean = (torch.sigmoid(model(norm_t(rgb), i_t))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        bf_list.append(compute_bf2px(p_clean, gt, tol=2))

        # Unseen OOD Corruptions
        for om in ood_modes:
            rgb_ood = apply_unseen_ood(rgb, om, idx)
            p_ood = (torch.sigmoid(model(norm_t(rgb_ood), i_t))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
            ood_stats[om][0] += int(((p_ood == 1) & (gt == 1)).sum())
            ood_stats[om][1] += int(((p_ood == 1) & (gt == 0)).sum())
            ood_stats[om][2] += int(((p_ood == 0) & (gt == 1)).sum())

    out = {"BF2px": round(float(np.mean(bf_list)), 2)}
    f1s = []
    for om, (tp, fp, fn) in ood_stats.items():
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-6) * 100.0
        out[om + "_F1"] = round(float(f1), 2)
        f1s.append(f1)
    out["ood_mean_F1"] = round(float(np.mean(f1s)), 2)
    return out


def build_model(args):
    mit = "checkpoints/pretrained/mit_b2_20220624-66e8bf70.pth"
    s1 = args.stage1_ckpt
    if args.mode == "thermoplug_v5":
        return ThermoPlugFSV5(
            rgb_foundation_ckpt=s1,
            t_dims=(32, 48, 64, 96),
            rank=args.rank,
            enc_adapter_rank=args.enc_rank,
            freeze_rgb=True,
            fusion_mode=args.fusion_mode,
            use_sobel=not args.no_sobel,
            use_laplacian=not args.no_laplacian,
            zero_init=True,
            use_intra_inject=args.intra_inject,
        ), True
    elif args.mode == "cmx_b2_fair":
        return CMXB2(imagenet_ckpt=mit, stage1_ckpt=s1), False
    elif args.mode == "irfusionformer_fair":
        return IRFusionFormerBaseline(imagenet_ckpt=mit, stage1_ckpt=s1), False
    elif args.mode == "early_fusion_fair":
        return EarlyFusionB2(stage1_ckpt=s1), False
    elif args.mode == "full_ft_fair":
        return ThermoPlugFS(rgb_foundation_ckpt=s1, freeze_rgb=False), False
    raise ValueError(args.mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True,
                        choices=["thermoplug_v5", "cmx_b2_fair", "irfusionformer_fair", "early_fusion_fair", "full_ft_fair"])
    parser.add_argument("--fusion_mode", type=str, default="asdf_v2",
                        choices=["asdf_v2", "additive", "sym_attn", "rgb2t_only", "t2rgb_only"])
    parser.add_argument("--no_sobel", action="store_true")
    parser.add_argument("--no_laplacian", action="store_true")
    parser.add_argument("--intra_inject", action="store_true")
    parser.add_argument("--shot", type=str, default="20", choices=["5", "10", "20", "full"])
    parser.add_argument("--split_mode", type=str, default="358_90", choices=["358_90", "382_66"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--img_size", type=int, default=448)
    parser.add_argument("--stage1_ckpt", type=str, default="checkpoints/stage1_rgb_public3/best_rgb_foundation.pth")
    parser.add_argument("--out_dir", type=str, default="results/public3_v5_fair")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--eval_source_retention", action="store_true")
    parser.add_argument("--save_ckpt", action="store_true")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--enc_rank", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")
    set_seed(2026 + args.seed * 100)

    sp = json.load(open("splits/irt_pavement_splits.json"))
    if args.split_mode == "382_66":
        # Official Liu et al. (TITS 2022) 382 train / 66 test count (stratified deterministic split)
        all_items = sorted(sp["full_train"] + sp["test"], key=lambda r: r["stem"])
        sorted_idx = np.argsort([r["fg_ratio"] for r in all_items])
        rng_off = np.random.RandomState(42)
        test_idx = set()
        for b in np.array_split(sorted_idx, 6):
            test_idx.update(rng_off.choice(b, size=11, replace=False).tolist())  # 6 * 11 = 66
        test_items = [all_items[i] for i in sorted(test_idx)]
        train_items = [all_items[i] for i in range(len(all_items)) if i not in test_idx]
        bs, steps = 8, 1200
    else:
        test_items = sp["test"]
        if args.shot == "full":
            train_items, bs, steps = sp["full_train"], 8, 1200
        else:
            k = int(args.shot)
            train_items, bs, steps = sp["few_shot"][f"seed_{args.seed}"][f"{k}shot"], min(4, k), {5: 300, 10: 400, 20: 500}[k]

    name_core = f"{args.mode}_{args.fusion_mode}" if args.mode == "thermoplug_v5" else args.mode
    if args.tag:
        name_core = f"{name_core}_{args.tag}"
    if args.split_mode == "382_66":
        run_name = f"{name_core}_official382_66_s{args.seed}"
    else:
        run_name = f"{name_core}_{args.shot}shot_s{args.seed}"
    out_json = os.path.join(args.out_dir, f"{run_name}.json")
    if os.path.exists(out_json):
        print(f"[SKIP EXISTS] {run_name}", flush=True)
        return

    model, is_v5 = build_model(args)
    model = model.to(device)
    trainable_M = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    total_M = sum(p.numel() for p in model.parameters()) / 1e6

    repeat = max(1, (steps * bs) // len(train_items) + 2)
    # 100% FAIR: ALL models receive the EXACT SAME degradation-induced modality dropout!
    ds = RGBTCrackDataset(train_items, img_size=args.img_size, is_train=True, repeat=repeat, return_degraded=True)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    if is_v5:
        gate_p, other_p = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in n for k in ["gamma_inject", "beta_suppress", "alpha_sharp", "intra_t_gates", "hr_delta_head", ".scale"]):
                gate_p.append(p)
            else:
                other_p.append(p)
        opt = torch.optim.AdamW([
            {"params": other_p, "lr": 6e-4, "weight_decay": 1e-2},
            {"params": gate_p,  "lr": 2e-3, "weight_decay": 0.0},
        ])
    else:
        # Standard full-backbone fine-tuning LR (same as run_baselines_rgbt.py)
        enc_p, dec_p = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "enc" in n or "encoder" in n:
                enc_p.append(p)
            else:
                dec_p.append(p)
        opt = torch.optim.AdamW([
            {"params": enc_p, "lr": 1e-4, "weight_decay": 1e-2},
            {"params": dec_p, "lr": 4e-4, "weight_decay": 1e-2},
        ])

    wu = max(20, int(0.1 * steps))
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / wu if s < wu else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - wu) / max(1, steps - wu)))),
    )
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    model.train()
    step = 0
    for batch in loader:
        if step >= steps:
            break
        rgb, ir, rgb_deg, msk, _ = batch
        rgb = rgb.to(device, non_blocking=True)
        ir = ir.to(device, non_blocking=True)
        rgb_deg = rgb_deg.to(device, non_blocking=True)
        msk = msk.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            if is_v5:
                logits, aux = model(rgb, ir, return_aux=True)
                loss = bce_dice_loss(logits, msk)
                loss = loss + 0.2 * frozen_prototype_alignment_loss(aux["t_proto_feat"], aux["dec_feat_rgb"], msk)
                loss = loss + 0.15 * bce_dice_loss(aux["aux_t_logits"], msk)
                loss = loss + 0.6 * bce_dice_loss(model(rgb_deg, ir, return_aux=False), msk)
            else:
                logits = model(rgb, ir)
                logits_deg = model(rgb_deg, ir)
                loss = bce_dice_loss(logits, msk) + 0.6 * bce_dice_loss(logits_deg, msk)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
        scaler.step(opt)
        scaler.update()
        sch.step()
        step += 1

    elapsed = time.time() - t0
    res = evaluate_rgbt_suite(model, test_items, img_size=args.img_size, device=device)
    extra = eval_bf2px_and_ood(model, test_items, img_size=args.img_size, device=device)

    out = {
        "run_name": run_name,
        "trainable_M": round(trainable_M, 3),
        "total_M": round(total_M, 3),
        "time_s": round(elapsed, 1),
        "metrics": res,
        "extra": extra,
    }
    if args.eval_source_retention:
        out["source_rgb_retention"] = eval_source_rgb_retention(model, device=device)

    json.dump(out, open(out_json, "w"), indent=2)
    if args.save_ckpt:
        os.makedirs("checkpoints/stage2_v5_fair", exist_ok=True)
        sd = {k: v.cpu() for k, v in model.state_dict().items() if not (is_v5 and k.startswith("rgb_net."))}
        torch.save({"state_dict": sd}, f"checkpoints/stage2_v5_fair/{run_name}.pth")

    ret_str = ""
    if "source_rgb_retention" in out:
        ret_str = f" | SrcRGB={out['source_rgb_retention']['Macro_Avg']['mIoU']:.2f}"
    print(
        f"[{run_name:34s}] ({trainable_M:5.2f}M, {elapsed:4.0f}s) "
        f"Clean={res['clean_rgbt']['mIoU']:5.2f} BF2={extra['BF2px']:5.2f} | "
        f"T={res['t_only']['F1']:5.2f} DS={res['corrupt_darkshad']['F1']:5.2f} Oil={res['corrupt_oil']['F1']:5.2f} | "
        f"OOD(Fog={extra['ood_fog_F1']:4.1f},Glr={extra['ood_glare_F1']:4.1f},Jpg={extra['ood_jpeg_noise_F1']:4.1f},Avg={extra['ood_mean_F1']:4.1f}){ret_str}",
        flush=True,
    )


if __name__ == "__main__":
    main()
