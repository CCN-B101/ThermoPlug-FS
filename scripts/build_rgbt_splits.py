import os
import json
import cv2
import numpy as np
from pathlib import Path
from collections import Counter

IRT_ROOT = Path("./datasets/IRT_Pavement")
OUT_DIR = Path("./splits")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    rgb_dir = IRT_ROOT / "01-Visible images"
    ir_dir  = IRT_ROOT / "02-Infrared images"
    fus_dir = IRT_ROOT / "03-Fusion(50IRT) images"
    msk_dir = IRT_ROOT / "04-Ground truth"

    rgb_map = {f.stem: f for f in rgb_dir.iterdir() if f.is_file()}
    ir_map  = {f.stem: f for f in ir_dir.iterdir() if f.is_file()}
    fus_map = {f.stem: f for f in fus_dir.iterdir() if f.is_file()}
    msk_map = {f.stem: f for f in msk_dir.iterdir() if f.is_file()}

    common_stems = sorted(set(rgb_map) & set(ir_map) & set(msk_map))
    print(f"=== IRT_Pavement 配对校验: 共 {len(common_stems)} 对完整 RGB+IR+Mask ===")

    prefixes = Counter(s[:3] for s in common_stems)
    print("  文件名前缀分布:", dict(prefixes))

    records = []
    for stem in common_stems:
        rgb_p = rgb_map[stem]
        ir_p  = ir_map[stem]
        msk_p = msk_map[stem]
        fus_p = fus_map.get(stem, None)

        rgb = cv2.imread(str(rgb_p), cv2.IMREAD_COLOR)
        msk = cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE)
        fg_ratio = float((msk > 127).mean())
        mean_luma = float(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).mean())

        records.append({
            "stem": stem,
            "rgb": str(rgb_p.resolve()),
            "ir": str(ir_p.resolve()),
            "fusion": str(fus_p.resolve()) if fus_p else "",
            "mask": str(msk_p.resolve()),
            "fg_ratio": round(fg_ratio, 6),
            "mean_luma": round(mean_luma, 2),
        })

    # 按裂缝占比排序后做 5 层分层抽样，固定抽出 90 张独立测试集（20%），确保测试集与训练池分布完全一致
    sorted_idx = np.argsort([r["fg_ratio"] for r in records])
    rng_test = np.random.RandomState(2026)
    test_indices = set()
    n_bins = 9
    bins = np.array_split(sorted_idx, n_bins)
    for b in bins:
        chosen = rng_test.choice(b, size=10, replace=False)  # 9 * 10 = 90 test samples
        test_indices.update(chosen.tolist())

    test_set = [records[i] for i in sorted(test_indices)]
    train_pool = [records[i] for i in range(len(records)) if i not in test_indices]

    # 按暗光/正常光标记测试子集（后 1/3 最暗图像记为 dark_subset，便于论文做暗光专项评估）
    luma_thresh = float(np.percentile([r["mean_luma"] for r in test_set], 33.3))
    for r in test_set:
        r["is_dark"] = bool(r["mean_luma"] <= luma_thresh)

    print(f"  固定划分: train_pool={len(train_pool)} | test={len(test_set)} (其中暗光测试子集={sum(r['is_dark'] for r in test_set)}张, 亮度阈值={luma_thresh:.1f})")
    print(f"  裂缝像素占比: train_pool={np.mean([r['fg_ratio'] for r in train_pool])*100:.2f}% | test={np.mean([r['fg_ratio'] for r in test_set])*100:.2f}%")

    # 为 5 个独立随机种子生成严格嵌套的 5-shot / 10-shot / 20-shot 列表（同一种子下 5 ⊂ 10 ⊂ 20，科学对比最严谨）
    few_shot_splits = {}
    for seed in range(5):
        rng = np.random.RandomState(1000 + seed)
        # 按裂缝占比分 5 桶，保证即使 5-shot 也覆盖细/中/粗裂缝，避免极端全空/全粗样本
        pool_sorted = np.argsort([r["fg_ratio"] for r in train_pool])
        strata = np.array_split(pool_sorted, 5)
        perm_per_stratum = [rng.permutation(s).tolist() for s in strata]

        shot5, shot10, shot20 = [], [], []
        for s_list in perm_per_stratum:
            shot5.extend(s_list[:1])    # 5 * 1 = 5
            shot10.extend(s_list[:2])   # 5 * 2 = 10
            shot20.extend(s_list[:4])   # 5 * 4 = 20

        few_shot_splits[f"seed_{seed}"] = {
            "5shot":  [train_pool[i] for i in shot5],
            "10shot": [train_pool[i] for i in shot10],
            "20shot": [train_pool[i] for i in shot20],
        }

    out_obj = {
        "dataset": "IRT_Pavement",
        "total": len(records),
        "test": test_set,
        "full_train": train_pool,
        "few_shot": few_shot_splits,
    }
    out_path = OUT_DIR / "irt_pavement_splits.json"
    with open(out_path, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f">>> 已保存标准 5 种子 RGB-T 小样本划分至: {out_path}")

if __name__ == "__main__":
    main()
