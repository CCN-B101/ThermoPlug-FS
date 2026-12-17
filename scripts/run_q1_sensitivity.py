import os, sys, time, json, math, argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, ".")
from models.thermoplug_v4 import ThermoPlugFSFinal
from models.baselines_rgbt import EarlyFusionB2
from models.mdss_thermoplug import MDSSegNetThermoPlug
from datasets.rgbt_dataset import RGBTCrackDataset
from scripts.train_stage2_rgbt import set_seed, bce_dice_loss, frozen_prototype_alignment_loss, evaluate_rgbt_suite


def replace_gn_with_bn(module):
    """Replace all GroupNorm inside trainable plug-in with BatchNorm2d for 5-shot GN vs BN ablation."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.GroupNorm):
            setattr(module, name, nn.BatchNorm2d(child.num_channels))
        else:
            replace_gn_with_bn(child)


def train_thermoplug_variant(shot, seed, gpu, enc_rank=16, rank=32, lam_deg=0.6, use_bn=False, tag=""):
    out_dir = "results/public3_sensitivity"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{tag}_{shot}shot_s{seed}.json")
    if os.path.exists(out_path):
        print(f"[SKIP] {out_path} exists", flush=True)
        return

    device = torch.device(f"cuda:{gpu}")
    set_seed(2026 + seed * 100)
    sp = json.load(open("splits/irt_pavement_splits.json"))
    test_items = sp["test"]
    s1 = "checkpoints/stage1_rgb_public3/best_rgb_foundation.pth"

    model = ThermoPlugFSFinal(
        rgb_foundation_ckpt=s1,
        t_dims=(32, 48, 64, 96),
        rank=rank,
        enc_adapter_rank=enc_rank,
        freeze_rgb=True,
    )
    if use_bn:
        # Only convert trainable plug-in modules (keep frozen rgb_net untouched!)
        for attr in ["thermal_adapter", "asdf", "cmdc", "hr_refiner", "proto_proj", "aux_t_head"]:
            if hasattr(model, attr):
                replace_gn_with_bn(getattr(model, attr))
    model = model.to(device)

    trainable_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    total_m = sum(p.numel() for p in model.parameters()) / 1e6

    k = int(shot)
    train_items = sp["few_shot"][f"seed_{seed}"][f"{k}shot"]
    bs = min(4, k)
    steps = {5: 300, 10: 400, 20: 500}[k]
    repeat = max(1, (steps * bs) // len(train_items) + 2)
    use_deg = (lam_deg > 0.0)
    ds = RGBTCrackDataset(train_items, img_size=448, is_train=True, repeat=repeat, return_degraded=use_deg)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    gate_p, other_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(kw in n for kw in ["gamma_inject", "beta_suppress", "hr_delta_head", ".scale"]):
            gate_p.append(p)
        else:
            other_p.append(p)

    opt = torch.optim.AdamW([
        {"params": other_p, "lr": 6e-4, "weight_decay": 1e-2},
        {"params": gate_p, "lr": 2e-3, "weight_decay": 0.0},
    ])
    wu = max(20, int(0.1 * steps))
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / wu if s < wu else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - wu) / max(1, steps - wu)))),
    )
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()
    step = 0
    model.train()
    model.rgb_net.eval()

    for batch in loader:
        if step >= steps:
            break
        if use_deg:
            rgb, ir, rgb_deg, msk, _ = batch
            rgb_deg = rgb_deg.to(device, non_blocking=True)
        else:
            rgb, ir, msk, _ = batch
            rgb_deg = None
        rgb, ir, msk = rgb.to(device, non_blocking=True), ir.to(device, non_blocking=True), msk.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            logits_c, aux_c = model(rgb, ir, return_aux=True)
            loss = bce_dice_loss(logits_c, msk)
            loss = loss + 0.20 * frozen_prototype_alignment_loss(aux_c["t_proto_feat"], aux_c["dec_feat_rgb"], msk)
            loss = loss + 0.15 * bce_dice_loss(aux_c["aux_t_logits"], msk)
            if rgb_deg is not None:
                logits_d = model(rgb_deg, ir, return_aux=False)
                loss = loss + lam_deg * bce_dice_loss(logits_d, msk)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(other_p + gate_p, 2.0)
        scaler.step(opt)
        scaler.update()
        sch.step()
        step += 1

    res = evaluate_rgbt_suite(model, test_items, img_size=448, device=device)
    out = {
        "tag": tag, "shot": shot, "seed": seed,
        "enc_rank": enc_rank, "rank": rank, "lam_deg": lam_deg, "use_bn": use_bn,
        "total_params_M": round(total_m, 3), "trainable_params_M": round(trainable_m, 3),
        "train_sec": round(time.time() - t0, 1),
        "metrics": res,
    }
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"[{tag:18s} {shot}s_s{seed}] ({time.time()-t0:4.1f}s) P={trainable_m:.2f}M | "
          f"Clean={res['clean_rgbt']['mIoU']:.2f} | T={res['t_only']['F1']:.2f} | "
          f"DS={res['corrupt_darkshad']['F1']:.2f} | Oil={res['corrupt_oil']['F1']:.2f}", flush=True)


def save_extra_20shot_ckpts(gpu):
    """Save 20-shot Seed 0 checkpoints for EarlyFusion-B2 and MDSSegNet+ThermoPlug for full degradation curves."""
    os.makedirs("checkpoints/stage2_public3", exist_ok=True)
    device = torch.device(f"cuda:{gpu}")
    sp = json.load(open("splits/irt_pavement_splits.json"))
    train_items = sp["few_shot"]["seed_0"]["20shot"]
    repeat = max(1, (500 * 4) // len(train_items) + 2)

    # 1. EarlyFusion-B2 20-shot Seed 0
    ef_ckpt = "checkpoints/stage2_public3/early_fusion_20shot_s0.pth"
    if not os.path.exists(ef_ckpt):
        set_seed(2026)
        m = EarlyFusionB2(stage1_ckpt="checkpoints/stage1_rgb_public3/best_rgb_foundation.pth").to(device)
        ds = RGBTCrackDataset(train_items, img_size=448, is_train=True, repeat=repeat, return_degraded=False)
        loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-2)
        scaler = torch.amp.GradScaler("cuda")
        for step, batch in enumerate(loader):
            if step >= 500:
                break
            lr_m = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / 500))
            opt.param_groups[0]["lr"] = 1e-4 * lr_m
            rgb, ir, msk, _ = batch
            rgb, ir, msk = rgb.to(device), ir.to(device), msk.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = bce_dice_loss(m(rgb, ir), msk)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        torch.save({"state_dict": m.state_dict()}, ef_ckpt)
        print("Saved", ef_ckpt, flush=True)

    # 2. MDSSegNet + ThermoPlug 20-shot Seed 0
    mp_ckpt = "checkpoints/stage2_public3/mdss_thermoplug_20shot_s0.pth"
    if not os.path.exists(mp_ckpt):
        set_seed(2026)
        m = MDSSegNetThermoPlug(mdss_ckpt="checkpoints/stage1_mdss_public3/best_mdss_foundation.pth").to(device)
        ds = RGBTCrackDataset(train_items, img_size=448, is_train=True, repeat=repeat, return_degraded=True)
        loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        gate_p, other_p = [], []
        for n, p in m.named_parameters():
            if not p.requires_grad: continue
            if any(kw in n for kw in ["gamma_inject", "beta_suppress", "hr_delta_head", ".scale"]):
                gate_p.append(p)
            else:
                other_p.append(p)
        opt = torch.optim.AdamW([
            {"params": other_p, "lr": 6e-4, "weight_decay": 1e-2},
            {"params": gate_p, "lr": 2e-3, "weight_decay": 0.0},
        ])
        scaler = torch.amp.GradScaler("cuda")
        m.train(); m.rgb_net.eval()
        for step, batch in enumerate(loader):
            if step >= 500:
                break
            lr_m = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / 500))
            opt.param_groups[0]["lr"] = 6e-4 * lr_m
            opt.param_groups[1]["lr"] = 2e-3 * lr_m
            rgb, ir, rgb_d, msk, _ = batch
            rgb, ir, rgb_d, msk = rgb.to(device), ir.to(device), rgb_d.to(device), msk.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                lc, ac = m(rgb, ir, return_aux=True)
                ld = m(rgb_d, ir, return_aux=False)
                loss = bce_dice_loss(lc, msk) + 0.6 * bce_dice_loss(ld, msk) + 0.15 * bce_dice_loss(ac["aux_t_logits"], msk)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        torch.save({"state_dict": {k: v for k, v in m.state_dict().items() if not k.startswith("rgb_net.")}}, mp_ckpt)
        print("Saved", mp_ckpt, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0, choices=[0, 1])
    args = ap.parse_args()

    # Split 27 lightweight sensitivity runs evenly across GPU 0 and GPU 1 (~3.5 min total wall time!)
    jobs = []
    for s in [0, 1, 2]:
        jobs.append(("20", s, 4,  32, 0.6, False, "enc_r4"))
        jobs.append(("20", s, 8,  32, 0.6, False, "enc_r8"))
        jobs.append(("20", s, 32, 32, 0.6, False, "enc_r32"))
        jobs.append(("20", s, 16, 32, 0.2, False, "lam_0p2"))
        jobs.append(("20", s, 16, 32, 0.4, False, "lam_0p4"))
        jobs.append(("20", s, 16, 32, 1.0, False, "lam_1p0"))
        jobs.append(("20", s, 16, 16, 0.6, False, "asdf_r16"))
        jobs.append(("20", s, 16, 64, 0.6, False, "asdf_r64"))
        jobs.append(("5",  s, 16, 32, 0.6, True,  "bn_instead_gn"))

    if args.worker == 0:
        save_extra_20shot_ckpts(gpu=0)

    my_jobs = [j for idx, j in enumerate(jobs) if idx % 2 == args.worker]
    for shot, seed, er, ar, ld, ubn, tag in my_jobs:
        train_thermoplug_variant(shot, seed, args.worker, enc_rank=er, rank=ar, lam_deg=ld, use_bn=ubn, tag=tag)
    print(f">>> WORKER {args.worker} ALL SENSITIVITY JOBS DONE!", flush=True)
