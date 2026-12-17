import os, sys, time, json, math, argparse
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, ".")
from models.thermoplug_v4 import ThermoPlugFSFinal
from datasets.rgbt_dataset import RGBTCrackDataset
from scripts.train_stage2_rgbt import set_seed, bce_dice_loss, frozen_prototype_alignment_loss, evaluate_rgbt_suite
from scripts.run_baselines_rgbt import eval_source_rgb_retention


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shot", type=str, default="5", choices=["0", "5", "10", "20", "full"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--img_size", type=int, default=448)
    parser.add_argument("--stage1_ckpt", type=str, default="checkpoints/stage1_rgb_public3/best_rgb_foundation.pth")
    parser.add_argument("--out_dir", type=str, default="results/public3_v4_main")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--eval_source_retention", action="store_true")
    parser.add_argument("--save_ckpt", action="store_true")
    # Ablation switches
    parser.add_argument("--no_enc_adapter", action="store_true")
    parser.add_argument("--no_cmdc", action="store_true")
    parser.add_argument("--no_grad_sharp", action="store_true")
    parser.add_argument("--no_rad_suppress", action="store_true")
    parser.add_argument("--no_zero_init", action="store_true")
    parser.add_argument("--no_hr_refiner", action="store_true")
    parser.add_argument("--no_proto", action="store_true")
    parser.add_argument("--no_deg_dropout", action="store_true")
    parser.add_argument("--no_aux_t", action="store_true")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--enc_rank", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")
    set_seed(2026 + args.seed * 100)

    sp = json.load(open("splits/irt_pavement_splits.json"))
    test_items = sp["test"]

    model = ThermoPlugFSFinal(
        rgb_foundation_ckpt=args.stage1_ckpt,
        t_dims=(32, 48, 64, 96),
        rank=args.rank,
        enc_adapter_rank=args.enc_rank,
        freeze_rgb=True,
        use_enc_adapter=not args.no_enc_adapter,
        use_grad_sharp=not args.no_grad_sharp,
        use_rad_suppress=not args.no_rad_suppress,
        zero_init=not args.no_zero_init,
        use_cmdc=not args.no_cmdc,
        use_hr_refiner=not args.no_hr_refiner,
    ).to(device)

    run_name = "thermoplug_v4" + (f"_{args.tag}" if args.tag else "") + f"_{args.shot}shot_s{args.seed}"

    if args.shot == "0":
        res = evaluate_rgbt_suite(model, test_items, img_size=args.img_size, device=device)
        out = {"args": vars(args), "metrics": res}
        if args.eval_source_retention:
            out["source_rgb_retention"] = eval_source_rgb_retention(model, device=device)
        json.dump(out, open(os.path.join(args.out_dir, f"{run_name}.json"), "w"), indent=2)
        print(f"[{run_name:36s}] Clean={res['clean_rgbt']['mIoU']:5.2f}/{res['clean_rgbt']['F1']:5.2f}", flush=True)
        return

    if args.shot == "full":
        train_items, bs, steps = sp["full_train"], 8, 1200
    else:
        k = int(args.shot)
        train_items, bs, steps = sp["few_shot"][f"seed_{args.seed}"][f"{k}shot"], min(4, k), {5: 300, 10: 400, 20: 500}[k]

    repeat = max(1, (steps * bs) // len(train_items) + 2)
    use_deg = not args.no_deg_dropout
    ds = RGBTCrackDataset(train_items, img_size=args.img_size, is_train=True, repeat=repeat, return_degraded=use_deg)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    gate_p, other_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in ["gamma_inject", "beta_suppress", "hr_delta_head", ".scale"]):
            gate_p.append(p)
        else:
            other_p.append(p)

    opt = torch.optim.AdamW([
        {"params": other_p, "lr": 6e-4, "weight_decay": 1e-2},
        {"params": gate_p,  "lr": 2e-3, "weight_decay": 0.0},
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
        if use_deg:
            rgb, ir, rgb_deg, msk, _ = batch
            rgb_deg = rgb_deg.to(device, non_blocking=True)
        else:
            rgb, ir, msk, _ = batch
            rgb_deg = None
        rgb, ir, msk = rgb.to(device, non_blocking=True), ir.to(device, non_blocking=True), msk.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            logits, aux = model(rgb, ir, return_aux=True)
            loss = bce_dice_loss(logits, msk)
            if not args.no_proto:
                loss = loss + 0.2 * frozen_prototype_alignment_loss(aux["t_proto_feat"], aux["dec_feat_rgb"], msk)
            if not args.no_aux_t:
                loss = loss + 0.15 * bce_dice_loss(aux["aux_t_logits"], msk)
            if rgb_deg is not None:
                loss = loss + 0.6 * bce_dice_loss(model(rgb_deg, ir, return_aux=False), msk)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(other_p + gate_p, 2.0)
        scaler.step(opt)
        scaler.update()
        sch.step()
        step += 1

    dt = time.time() - t0
    res = evaluate_rgbt_suite(model, test_items, img_size=args.img_size, device=device)
    out = {"args": vars(args), "train_sec": round(dt, 1), "metrics": res}
    if args.eval_source_retention:
        out["source_rgb_retention"] = eval_source_rgb_retention(model, device=device)
    if args.save_ckpt:
        sd = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("rgb_net.")}
        torch.save({"args": vars(args), "state_dict": sd, "metrics": res}, f"checkpoints/stage2_v4_final/{run_name}.pth")

    json.dump(out, open(os.path.join(args.out_dir, f"{run_name}.json"), "w"), indent=2)
    print(
        f"[{run_name:36s}] ({dt:5.1f}s) "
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
