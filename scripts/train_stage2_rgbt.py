import os
import sys
import time
import json
import math
import random
import argparse

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, ".")
from models.thermoplug_fs import ThermoPlugFS
from datasets.rgbt_dataset import RGBTCrackDataset, degrade_rgb_realistic, IMAGENET_MEAN, IMAGENET_STD


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def bce_dice_loss(logits, targets, smooth=1.0):
    logits_f = logits.float()
    targets_f = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f)
    probs = torch.sigmoid(logits_f)
    dims = (1, 2, 3)
    inter = (probs * targets_f).sum(dim=dims)
    union = probs.sum(dim=dims) + targets_f.sum(dim=dims)
    dice = 1.0 - ((2.0 * inter + smooth) / (union + smooth)).mean()
    return 0.5 * bce + 0.5 * dice


def frozen_prototype_alignment_loss(t_feat, rgb_feat_frozen, mask):
    """
    Align thermal adapter foreground/background feature prototypes to the frozen
    large-scale RGB crack prototypes so 5-shot thermal learning never collapses.
    """
    m = F.interpolate(mask.float(), size=t_feat.shape[2:], mode="nearest")  # (B, 1, H, W)
    t_n = F.normalize(t_feat.float(), dim=1, eps=1e-6)
    r_n = F.normalize(rgb_feat_frozen.detach().float(), dim=1, eps=1e-6)

    fg_w = (m > 0.5).float()
    bg_w = 1.0 - fg_w
    fg_cnt = fg_w.sum(dim=(0, 2, 3))
    bg_cnt = bg_w.sum(dim=(0, 2, 3))

    if fg_cnt.item() < 10.0 or bg_cnt.item() < 10.0:
        return t_feat.new_tensor(0.0)

    p_t_fg = F.normalize((t_n * fg_w).sum(dim=(0, 2, 3)) / (fg_cnt + 1e-6), dim=0)
    p_r_fg = F.normalize((r_n * fg_w).sum(dim=(0, 2, 3)) / (fg_cnt + 1e-6), dim=0)
    p_t_bg = F.normalize((t_n * bg_w).sum(dim=(0, 2, 3)) / (bg_cnt + 1e-6), dim=0)
    p_r_bg = F.normalize((r_n * bg_w).sum(dim=(0, 2, 3)) / (bg_cnt + 1e-6), dim=0)

    loss_pos = (1.0 - (p_t_fg * p_r_fg).sum()) + (1.0 - (p_t_bg * p_r_bg).sum())
    loss_sep = F.relu((p_t_fg * p_r_bg).sum() - 0.1) + F.relu((p_t_bg * p_r_fg).sum() - 0.1)
    return loss_pos + 0.5 * loss_sep


def compute_metrics_from_conf(tp, fp, fn, tn):
    eps = 1e-7
    iou_fg = tp / (tp + fp + fn + eps)
    iou_bg = tn / (tn + fp + fn + eps)
    miou = 0.5 * (iou_fg + iou_bg)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2.0 * prec * rec / (prec + rec + eps)
    fpr = fp / (fp + tn + eps)
    return {
        "mIoU": round(miou * 100, 2),
        "IoU_fg": round(iou_fg * 100, 2),
        "F1": round(f1 * 100, 2),
        "Prec": round(prec * 100, 2),
        "Rec": round(rec * 100, 2),
        "FPR_pct": round(fpr * 100, 3),
    }


@torch.no_grad()
def evaluate_rgbt_suite(model, test_items, img_size=448, device="cuda"):
    """
    Comprehensive 6-condition evaluation on the untouched 90-image IRT_Pavement test set:
      1) clean_rgbt        : standard RGB + Thermal
      2) dark_subset_rgbt  : 30 darkest natural pavement images (RGB + Thermal)
      3) rgb_only          : Thermal missing (verifies exact zero-forgetting!)
      4) t_only            : RGB completely blacked out (extreme sensor failure!)
      5) corrupt_darkshad  : RGB hit by severe low-light + cast shadow (Thermal intact)
      6) corrupt_oil       : RGB hit by dark oil-stain clutter (Thermal intact)
    """
    model.eval()
    modes = ["clean_rgbt", "dark_subset_rgbt", "rgb_only", "t_only", "corrupt_darkshad", "corrupt_oil"]
    stats = {m: [0.0, 0.0, 0.0, 0.0] for m in modes}

    def norm_t(u8):
        x = (u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)

    for idx, it in enumerate(test_items):
        rgb = cv2.cvtColor(cv2.imread(it["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        ir  = cv2.cvtColor(cv2.imread(it["ir"],  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        msk = (cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)

        rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        ir  = cv2.resize(ir,  (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(msk, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

        rgb_t = norm_t(rgb)
        ir_t  = norm_t(ir)
        msk_t = torch.from_numpy(msk).float().view(1, 1, img_size, img_size).to(device)

        # Deterministic synthetic corruptions per test image (same across all models & seeds!)
        random.seed(50000 + idx)
        np.random.seed(50000 + idx)
        rgb_darkshad_t = norm_t(degrade_rgb_realistic(rgb, "dark_shadow"))
        random.seed(60000 + idx)
        np.random.seed(60000 + idx)
        rgb_oil_t = norm_t(degrade_rgb_realistic(rgb, "oil"))

        with torch.amp.autocast("cuda"):
            preds_map = {
                "clean_rgbt":       (torch.sigmoid(model(rgb_t, ir_t)) >= 0.5).float(),
                "rgb_only":         (torch.sigmoid(model(rgb_t, None)) >= 0.5).float(),
                "t_only":           (torch.sigmoid(model(torch.zeros_like(rgb_t), ir_t)) >= 0.5).float(),
                "corrupt_darkshad": (torch.sigmoid(model(rgb_darkshad_t, ir_t)) >= 0.5).float(),
                "corrupt_oil":      (torch.sigmoid(model(rgb_oil_t, ir_t)) >= 0.5).float(),
            }

        for m, pred in preds_map.items():
            tp = (pred * msk_t).sum().item()
            fp = (pred * (1.0 - msk_t)).sum().item()
            fn = ((1.0 - pred) * msk_t).sum().item()
            tn = ((1.0 - pred) * (1.0 - msk_t)).sum().item()
            stats[m][0] += tp; stats[m][1] += fp; stats[m][2] += fn; stats[m][3] += tn
            if m == "clean_rgbt" and it.get("is_dark", False):
                stats["dark_subset_rgbt"][0] += tp
                stats["dark_subset_rgbt"][1] += fp
                stats["dark_subset_rgbt"][2] += fn
                stats["dark_subset_rgbt"][3] += tn

    return {m: compute_metrics_from_conf(*stats[m]) for m in modes}


def run_one(args):
    device = torch.device(f"cuda:{args.gpu}")
    set_seed(2026 + args.seed * 100)

    with open("splits/irt_pavement_splits.json") as f:
        sp = json.load(f)
    test_items = sp["test"]

    model = ThermoPlugFS(
        rgb_foundation_ckpt="checkpoints/stage1_rgb/best_rgb_foundation.pth",
        t_dims=(32, 48, 64, 96),
        rank=32,
    ).to(device)

    # 0-shot: evaluate frozen RGB foundation directly (thermal=None vs corrupted RGB-only)
    if args.shot == "0":
        print("=== [0-shot] Frozen Stage-1 RGB Foundation on IRT_Pavement (No Thermal Training) ===", flush=True)
        res = evaluate_rgbt_suite(model, test_items, img_size=args.img_size, device=device)
        # Note: at step 0 with zero-init gates, clean_rgbt == rgb_only == frozen RGB foundation!
        out_path = os.path.join(args.out_dir, f"thermoplug_0shot.json")
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)
        print(f"  Clean={res['clean_rgbt']['mIoU']:.2f}/{res['clean_rgbt']['F1']:.2f} | "
              f"DarkSub={res['dark_subset_rgbt']['mIoU']:.2f}/{res['dark_subset_rgbt']['F1']:.2f} | "
              f"Dark+Shadow={res['corrupt_darkshad']['mIoU']:.2f}/{res['corrupt_darkshad']['F1']:.2f} | "
              f"Oil={res['corrupt_oil']['mIoU']:.2f}/{res['corrupt_oil']['F1']:.2f}", flush=True)
        return res

    # Select K-shot or Full-shot training items
    if args.shot == "full":
        train_items = sp["full_train"]
        batch_size = 8
        total_steps = 1200
        repeat = max(1, (total_steps * batch_size) // len(train_items) + 2)
    else:
        k = int(args.shot)
        train_items = sp["few_shot"][f"seed_{args.seed}"][f"{k}shot"]
        batch_size = min(4, k)
        # Repeat dataset so DataLoader runs smoothly across fixed gradient budget
        total_steps = {5: 300, 10: 400, 20: 500}.get(k, 400)
        repeat = max(1, (total_steps * batch_size) // len(train_items) + 2)

    train_ds = RGBTCrackDataset(
        train_items,
        img_size=args.img_size,
        is_train=True,
        repeat=repeat,
        return_degraded=not args.no_deg_dropout,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    # Differential LR: zero-init gates get higher LR & zero weight decay so they open smoothly
    gate_params, other_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "gamma_inject" in name or "beta_suppress" in name or "hr_delta_head" in name:
            gate_params.append(p)
        else:
            other_params.append(p)

    optimizer = torch.optim.AdamW([
        {"params": other_params, "lr": args.lr, "weight_decay": 1e-2},
        {"params": gate_params,  "lr": args.lr * 3.0, "weight_decay": 0.0},
    ])

    warmup_steps = max(20, int(0.1 * total_steps))
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    model.train()
    step = 0
    loss_acc = 0.0
    for batch in train_loader:
        if step >= total_steps:
            break
        if args.no_deg_dropout:
            rgb, ir, msk, _ = batch
            rgb_deg = None
        else:
            rgb, ir, rgb_deg, msk, _ = batch
            rgb_deg = rgb_deg.to(device, non_blocking=True)

        rgb = rgb.to(device, non_blocking=True)
        ir  = ir.to(device, non_blocking=True)
        msk = msk.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            logits_clean, aux = model(rgb, ir, return_aux=True)
            loss = bce_dice_loss(logits_clean, msk)

            if not args.no_proto:
                loss_p = frozen_prototype_alignment_loss(aux["t_proto_feat"], aux["dec_feat_rgb"], msk)
                loss = loss + args.w_proto * loss_p
            if "aux_t_logits" in aux:
                loss = loss + 0.15 * bce_dice_loss(aux["aux_t_logits"], msk)

            if rgb_deg is not None:
                logits_deg = model(rgb_deg, ir, return_aux=False)
                loss = loss + args.w_deg * bce_dice_loss(logits_deg, msk)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(other_params + gate_params, 2.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        loss_acc += loss.item()
        step += 1

    dt = time.time() - t0
    res = evaluate_rgbt_suite(model, test_items, img_size=args.img_size, device=device)

    tag = f"{args.shot}shot_s{args.seed}" if args.shot != "full" else f"full_s{args.seed}"
    if args.tag:
        tag = f"{args.tag}_{tag}"

    # Save lightweight adapter-only checkpoint (<6 MB!)
    adapter_sd = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("rgb_net.")}
    ckpt_path = os.path.join("checkpoints/stage2_thermoplug", f"adapter_{tag}.pth")
    torch.save({"args": vars(args), "adapter_state_dict": adapter_sd, "metrics": res}, ckpt_path)

    out_path = os.path.join(args.out_dir, f"thermoplug_{tag}.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)

    print(
        f"[{tag:14s}] ({dt:5.1f}s) "
        f"Clean={res['clean_rgbt']['mIoU']:5.2f}/{res['clean_rgbt']['F1']:5.2f} | "
        f"DarkSub={res['dark_subset_rgbt']['mIoU']:5.2f}/{res['dark_subset_rgbt']['F1']:5.2f} | "
        f"RGBonly={res['rgb_only']['mIoU']:5.2f} | "
        f"Tonly={res['t_only']['mIoU']:5.2f}/{res['t_only']['F1']:5.2f} | "
        f"Dark+Shad={res['corrupt_darkshad']['mIoU']:5.2f}/{res['corrupt_darkshad']['F1']:5.2f} | "
        f"Oil={res['corrupt_oil']['mIoU']:5.2f}/{res['corrupt_oil']['F1']:5.2f}",
        flush=True,
    )
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shot", type=str, default="5", choices=["0", "5", "10", "20", "full"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--img_size", type=int, default=448)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--w_proto", type=float, default=0.2)
    parser.add_argument("--w_deg", type=float, default=0.6)
    parser.add_argument("--no_proto", action="store_true")
    parser.add_argument("--no_deg_dropout", action="store_true")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--out_dir", type=str, default="results/stage2_pilot")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    run_one(args)
