import os, sys, time, json, math, random, argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, ".")
from models.thermoplug_fs import ThermoPlugFS
from models.mdss_thermoplug import MDSSegNetThermoPlug
from models.baselines_rgbt import (
    SegFormerB2RGB, EarlyFusionB2, CMXB2, IRFusionFormerBaseline, MDSSegNetRGB
)
from datasets.rgbt_dataset import RGBTCrackDataset, degrade_rgb_realistic, IMAGENET_MEAN, IMAGENET_STD
from scripts.train_stage2_rgbt import (
    set_seed, bce_dice_loss, frozen_prototype_alignment_loss, evaluate_rgbt_suite, compute_metrics_from_conf
)


class Fusion50Dataset(RGBTCrackDataset):
    """Uses the dataset's official 50%-IRT hardware fused images (03-Fusion(50IRT)) as RGB input."""
    def __getitem__(self, idx):
        it = self.items[idx % len(self.items)]
        fus = cv2.cvtColor(cv2.imread(it["fusion"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        ir  = cv2.cvtColor(cv2.imread(it["ir"],     cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        msk = (cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        if self.is_train:
            fus, ir, msk = self._sync_augment(fus, ir, msk)
        else:
            fus = cv2.resize(fus, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            ir  = cv2.resize(ir,  (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            msk = cv2.resize(msk, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        return self._norm(fus), self._norm(ir), torch.from_numpy(msk).float().unsqueeze(0), it["stem"]


@torch.no_grad()
def eval_source_rgb_retention(model, test_json="splits/rgb_public3_test.json", img_size=448, device="cuda"):
    """Evaluate RGB-only (thermal=None) retention on source public3 test sets to measure catastrophic forgetting."""
    from datasets.rgb_dataset import RGBCrackDataset
    model.eval()
    test_dict = json.load(open(test_json))
    out = {}
    for ds_name, items in test_dict.items():
        ds = RGBCrackDataset(items, img_size=img_size, is_train=False)
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
        tp = fp = fn = tn = 0.0
        for imgs, masks, _ in loader:
            imgs, masks = imgs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                logits = model(imgs, None)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            tp += (preds * masks).sum().item()
            fp += (preds * (1.0 - masks)).sum().item()
            fn += ((1.0 - preds) * masks).sum().item()
            tn += ((1.0 - preds) * (1.0 - masks)).sum().item()
        out[ds_name] = compute_metrics_from_conf(tp, fp, fn, tn)
    out["Macro_Avg"] = {
        "mIoU": round(float(np.mean([v["mIoU"] for v in out.values()])), 2),
        "F1": round(float(np.mean([v["F1"] for v in out.values()])), 2),
    }
    return out


def build_model(args):
    mit = "checkpoints/pretrained/mit_b2_20220624-66e8bf70.pth"
    s1 = args.stage1_ckpt
    mdss_s1 = args.mdss_ckpt

    if args.method == "thermoplug":
        return ThermoPlugFS(
            rgb_foundation_ckpt=s1,
            t_dims=(32, 48, 64, 96),
            rank=args.rank,
            freeze_rgb=not args.unfreeze_rgb,
            use_grad_sharp=not args.no_grad_sharp,
            use_rad_suppress=not args.no_rad_suppress,
            zero_init=not args.no_zero_init,
            use_hr_refiner=not args.no_hr_refiner,
        )
    elif args.method == "full_ft":
        return ThermoPlugFS(rgb_foundation_ckpt=s1, freeze_rgb=False)
    elif args.method == "mdss_thermoplug":
        return MDSSegNetThermoPlug(mdss_ckpt=mdss_s1)
    elif args.method == "mdss_rgb":
        m = MDSSegNetRGB(pretrained_backbone=False)
        ckpt = torch.load(mdss_s1, map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["model_state_dict"], strict=True)
        return m
    elif args.method == "segformer_rgb":
        return SegFormerB2RGB(imagenet_ckpt=mit, stage1_ckpt=s1)
    elif args.method == "early_fusion":
        return EarlyFusionB2(stage1_ckpt=s1)
    elif args.method == "cmx_b2":
        return CMXB2(imagenet_ckpt=mit, stage1_ckpt=s1)
    elif args.method == "irfusionformer":
        return IRFusionFormerBaseline(imagenet_ckpt=mit, stage1_ckpt=s1)
    elif args.method == "fusion50":
        from models.rgb_foundation import RGBCrackFoundation
        m = RGBCrackFoundation(pretrained_path=None)
        ckpt = torch.load(s1, map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["model_state_dict"], strict=True)
        class _Wrap(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net
            def forward(self, rgb, thermal=None):
                return self.net(rgb)
        return _Wrap(m)
    else:
        raise ValueError(f"Unknown method: {args.method}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, required=True,
                        choices=["thermoplug", "full_ft", "mdss_thermoplug", "mdss_rgb", "segformer_rgb", "early_fusion", "cmx_b2", "irfusionformer", "fusion50"])
    parser.add_argument("--shot", type=str, default="5", choices=["0", "5", "10", "20", "full"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--img_size", type=int, default=448)
    parser.add_argument("--stage1_ckpt", type=str, default="checkpoints/stage1_rgb_public3/best_rgb_foundation.pth")
    parser.add_argument("--mdss_ckpt", type=str, default="checkpoints/stage1_mdss_public3/best_mdss_foundation.pth")
    parser.add_argument("--out_dir", type=str, default="results/public3_main")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--eval_source_retention", action="store_true")
    parser.add_argument("--save_ckpt", action="store_true")
    # Ablation switches for thermoplug
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--unfreeze_rgb", action="store_true")
    parser.add_argument("--no_grad_sharp", action="store_true")
    parser.add_argument("--no_rad_suppress", action="store_true")
    parser.add_argument("--no_zero_init", action="store_true")
    parser.add_argument("--no_hr_refiner", action="store_true")
    parser.add_argument("--no_proto", action="store_true")
    parser.add_argument("--no_deg_dropout", action="store_true")
    parser.add_argument("--no_aux_t", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")
    set_seed(2026 + args.seed * 100)

    sp = json.load(open("splits/irt_pavement_splits.json"))
    test_items = sp["test"]
    model = build_model(args).to(device)

    run_name = f"{args.method}" + (f"_{args.tag}" if args.tag else "") + f"_{args.shot}shot_s{args.seed}"

    if args.shot == "0":
        res = evaluate_rgbt_suite(model, test_items, img_size=args.img_size, device=device)
        out = {"args": vars(args), "metrics": res}
        if args.eval_source_retention:
            out["source_rgb_retention"] = eval_source_rgb_retention(model, device=device)
        json.dump(out, open(os.path.join(args.out_dir, f"{run_name}.json"), "w"), indent=2)
        print(f"[{run_name:32s}] Clean={res['clean_rgbt']['mIoU']:5.2f}/{res['clean_rgbt']['F1']:5.2f} | DarkSub={res['dark_subset_rgbt']['mIoU']:5.2f} | DarkShad={res['corrupt_darkshad']['F1']:5.2f} | Oil={res['corrupt_oil']['F1']:5.2f}", flush=True)
        return

    if args.shot == "full":
        train_items = sp["full_train"]
        batch_size = 8
        total_steps = 1200
    else:
        k = int(args.shot)
        train_items = sp["few_shot"][f"seed_{args.seed}"][f"{k}shot"]
        batch_size = min(4, k)
        total_steps = {5: 300, 10: 400, 20: 500}.get(k, 400)

    repeat = max(1, (total_steps * batch_size) // len(train_items) + 2)
    is_thermo = args.method in ("thermoplug", "mdss_thermoplug")
    use_deg = is_thermo and (not args.no_deg_dropout)

    if args.method == "fusion50":
        train_ds = Fusion50Dataset(train_items, img_size=args.img_size, is_train=True, repeat=repeat, return_degraded=False)
    else:
        train_ds = RGBTCrackDataset(train_items, img_size=args.img_size, is_train=True, repeat=repeat, return_degraded=use_deg)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    # Optimizer setup tailored fairly per paradigm
    if is_thermo and not args.unfreeze_rgb:
        gate_p, other_p = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in n for k in ["gamma_inject", "beta_suppress", "hr_delta_head"]):
                gate_p.append(p)
            else:
                other_p.append(p)
        optimizer = torch.optim.AdamW([
            {"params": other_p, "lr": 5e-4, "weight_decay": 1e-2},
            {"params": gate_p,  "lr": 1.5e-3, "weight_decay": 0.0},
        ])
    else:
        # Standard full fine-tuning LR for heavy pretrained backbones (avoids blowing up ImageNet/Stage-1 weights!)
        base_lr = 1.0e-4 if args.method in ("cmx_b2", "irfusionformer", "segformer_rgb", "early_fusion", "full_ft", "fusion50") else 3.0e-4
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=base_lr, weight_decay=1e-2)

    warmup = max(20, int(0.1 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / warmup if s < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))),
    )
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    model.train()
    step = 0
    for batch in train_loader:
        if step >= total_steps:
            break
        if use_deg:
            rgb, ir, rgb_deg, msk, _ = batch
            rgb_deg = rgb_deg.to(device, non_blocking=True)
        else:
            rgb, ir, msk, _ = batch
            rgb_deg = None
        rgb, ir, msk = rgb.to(device, non_blocking=True), ir.to(device, non_blocking=True), msk.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            if is_thermo:
                logits, aux = model(rgb, ir, return_aux=True)
                loss = bce_dice_loss(logits, msk)
                if not args.no_proto:
                    loss = loss + 0.2 * frozen_prototype_alignment_loss(aux["t_proto_feat"], aux["dec_feat_rgb"], msk)
                if (not args.no_aux_t) and ("aux_t_logits" in aux):
                    loss = loss + 0.15 * bce_dice_loss(aux["aux_t_logits"], msk)
                if rgb_deg is not None:
                    loss = loss + 0.6 * bce_dice_loss(model(rgb_deg, ir, return_aux=False), msk)
            else:
                logits = model(rgb, ir)
                loss = bce_dice_loss(logits, msk)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step += 1

    dt = time.time() - t0

    # Evaluate on IRT_Pavement (special handling for fusion50 test images)
    if args.method == "fusion50":
        # Replace rgb path with fusion path for clean evaluation
        fus_test = [dict(it, rgb=it["fusion"]) for it in test_items]
        res = evaluate_rgbt_suite(model, fus_test, img_size=args.img_size, device=device)
    else:
        res = evaluate_rgbt_suite(model, test_items, img_size=args.img_size, device=device)

    out = {"args": vars(args), "train_sec": round(dt, 1), "metrics": res}
    if args.eval_source_retention:
        out["source_rgb_retention"] = eval_source_rgb_retention(model, device=device)

    if args.save_ckpt:
        os.makedirs("checkpoints/stage2_public3", exist_ok=True)
        sd = {k: v.cpu() for k, v in model.state_dict().items() if (not k.startswith("rgb_net.")) or (not is_thermo) or args.unfreeze_rgb}
        torch.save({"args": vars(args), "state_dict": sd, "metrics": res}, f"checkpoints/stage2_public3/{run_name}.pth")

    json.dump(out, open(os.path.join(args.out_dir, f"{run_name}.json"), "w"), indent=2)
    print(
        f"[{run_name:32s}] ({dt:5.1f}s) "
        f"Clean={res['clean_rgbt']['mIoU']:5.2f}/{res['clean_rgbt']['F1']:5.2f} | "
        f"DarkSub={res['dark_subset_rgbt']['mIoU']:5.2f}/{res['dark_subset_rgbt']['F1']:5.2f} | "
        f"RGBonly={res['rgb_only']['mIoU']:5.2f} | "
        f"Tonly={res['t_only']['mIoU']:5.2f}/{res['t_only']['F1']:5.2f} | "
        f"DarkShad={res['corrupt_darkshad']['mIoU']:5.2f}/{res['corrupt_darkshad']['F1']:5.2f} | "
        f"Oil={res['corrupt_oil']['mIoU']:5.2f}/{res['corrupt_oil']['F1']:5.2f}",
        flush=True,
    )

if __name__ == "__main__":
    main()
