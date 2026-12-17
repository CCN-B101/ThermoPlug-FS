import os
import sys
import time
import json
import math
import random
import argparse
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler

sys.path.insert(0, ".")
from models.rgb_foundation import RGBCrackFoundation
from datasets.rgb_dataset import RGBCrackDataset


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class DistributedBalancedSampler(Sampler):
    """Epoch-synchronized square-root balanced sampler for multi-GPU DDP."""
    def __init__(self, items, world_size, rank, power=0.5, seed=42):
        self.num_samples_total = len(items)
        self.world_size = world_size
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        counts = Counter(it["dataset"] for it in items)
        weights = [1.0 / (counts[it["dataset"]] ** power) for it in items]
        self.weights = torch.tensor(weights, dtype=torch.double)
        self.num_samples_per_rank = int(math.ceil(self.num_samples_total / world_size))
        self.total_size = self.num_samples_per_rank * world_size

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(self.weights, self.total_size, replacement=True, generator=g).tolist()
        return iter(indices[self.rank:self.total_size:self.world_size])

    def __len__(self):
        return self.num_samples_per_rank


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


@torch.no_grad()
def evaluate_datasets(model, split_dict, img_size=448, batch_size=16, device="cuda"):
    model.eval()
    results = {}
    for ds_name, items in split_dict.items():
        ds = RGBCrackDataset(items, img_size=img_size, is_train=False)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        tp = fp = fn = tn = 0.0
        for imgs, masks, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                logits = model(imgs)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            tp += (preds * masks).sum().item()
            fp += (preds * (1.0 - masks)).sum().item()
            fn += ((1.0 - preds) * masks).sum().item()
            tn += ((1.0 - preds) * (1.0 - masks)).sum().item()
        eps = 1e-7
        iou_fg = tp / (tp + fp + fn + eps)
        iou_bg = tn / (tn + fp + fn + eps)
        miou = 0.5 * (iou_fg + iou_bg)
        prec = tp / (tp + fp + eps)
        rec = tp / (tp + fn + eps)
        f1 = 2.0 * prec * rec / (prec + rec + eps)
        results[ds_name] = {
            "mIoU": round(miou * 100, 2),
            "IoU_fg": round(iou_fg * 100, 2),
            "F1": round(f1 * 100, 2),
            "Prec": round(prec * 100, 2),
            "Rec": round(rec * 100, 2),
        }
    macro_f1 = round(float(np.mean([v["F1"] for v in results.values()])), 2)
    macro_miou = round(float(np.mean([v["mIoU"] for v in results.values()])), 2)
    results["Macro_Avg"] = {"mIoU": macro_miou, "F1": macro_f1}
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--img_size", type=int, default=448)
    parser.add_argument("--lr_enc", type=float, default=1.2e-4)
    parser.add_argument("--lr_dec", type=float, default=6.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    is_main = (local_rank == 0)

    set_seed(args.seed + local_rank)

    with open("splits/rgb_public3_train_clean.json") as f:
        train_items = json.load(f)
    with open("splits/rgb_public3_val.json") as f:
        val_dict = json.load(f)
    with open("splits/rgb_public3_test.json") as f:
        test_dict = json.load(f)

    train_ds = RGBCrackDataset(train_items, img_size=args.img_size, is_train=True)
    sampler = DistributedBalancedSampler(train_items, world_size=world_size, rank=local_rank, power=0.5, seed=args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=6,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )

    model = RGBCrackFoundation(
        pretrained_path="checkpoints/pretrained/mit_b2_20220624-66e8bf70.pth",
        drop_path_rate=0.1,
    ).to(device)
    if is_ddp:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    raw_model = model.module if is_ddp else model
    optimizer = torch.optim.AdamW([
        {"params": raw_model.encoder.parameters(), "lr": args.lr_enc},
        {"params": raw_model.decoder.parameters(), "lr": args.lr_dec},
    ], weight_decay=0.01)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = 2 * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    best_f1 = -1.0
    best_path = "checkpoints/stage1_rgb_public3/best_rgb_foundation.pth"
    t0 = time.time()

    if is_main:
        print(f"=== Stage-1 RGB Foundation Training Start | GPUs={world_size} | Global BS={args.batch_size*world_size} | Steps/Epoch={len(train_loader)} ===", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        sampler.set_epoch(epoch)
        ep_loss = 0.0
        t_ep = time.time()

        for imgs, masks, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(imgs)
                loss = bce_dice_loss(logits, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ep_loss += loss.item()

        ep_loss /= len(train_loader)
        do_val = (epoch % 2 == 0) or (epoch >= args.epochs - 4) or (epoch == 1)

        if is_main:
            dt = time.time() - t_ep
            cur_lr = optimizer.param_groups[0]["lr"]
            print(f"[Epoch {epoch:02d}/{args.epochs}] loss={ep_loss:.4f} | enc_lr={cur_lr:.2e} | time={dt:.1f}s", flush=True)

            if do_val:
                val_res = evaluate_datasets(raw_model, val_dict, img_size=args.img_size, batch_size=16, device=device)
                summary = " | ".join([f"{k}: mIoU={v['mIoU']:.2f}, F1={v['F1']:.2f}" for k, v in val_res.items() if k != "Macro_Avg"])
                macro_f1 = val_res["Macro_Avg"]["F1"]
                macro_miou = val_res["Macro_Avg"]["mIoU"]
                print(f"   [VAL] {summary} || Macro mIoU={macro_miou:.2f}, Macro F1={macro_f1:.2f}", flush=True)
                if macro_f1 > best_f1:
                    best_f1 = macro_f1
                    torch.save({
                        "epoch": epoch,
                        "best_macro_f1": best_f1,
                        "val_metrics": val_res,
                        "model_state_dict": raw_model.state_dict(),
                    }, best_path)
                    print(f"   >>> [SAVED BEST] epoch={epoch}, Macro F1={best_f1:.2f}% -> {best_path}", flush=True)

        if is_ddp:
            dist.barrier()

    if is_main:
        print(f"\n=== 训练完成！总耗时 {(time.time()-t0)/60.0:.1f} 分钟，加载最佳权重并在 4 个独立测试集上考核 ===", flush=True)
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        test_res = evaluate_datasets(raw_model, test_dict, img_size=args.img_size, batch_size=16, device=device)
        with open("results/public3/stage1_rgb_public3_test_metrics.json", "w") as f:
            json.dump({"best_epoch": ckpt["epoch"], "val": ckpt["val_metrics"], "test": test_res}, f, indent=2)
        print("=== Stage-1 独立测试集最终成绩 ===")
        print(json.dumps(test_res, indent=2), flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
