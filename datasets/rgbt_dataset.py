import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def degrade_rgb_realistic(rgb_u8: np.ndarray, severity: str = "random"):
    """
    Physically-motivated RGB visual corruptions (keeping Thermal intact!):
      - low-light / dusk gamma drop
      - cast polygon shadow occlusion
      - dark oil-stain / surface contamination blobs
      - severe glare / contrast washout
    """
    out = rgb_u8.astype(np.float32)
    H, W = out.shape[:2]

    mode = severity
    if severity == "random":
        mode = random.choice(["dark", "shadow", "oil", "dark_shadow", "blur"])

    if "dark" in mode:
        factor = random.uniform(0.18, 0.45) if severity == "random" else 0.25
        gamma = random.uniform(1.6, 2.4) if severity == "random" else 2.0
        out = ((out / 255.0) ** gamma) * 255.0 * factor

    if "shadow" in mode:
        # Soft cast shadow polygon covering 30%~65% of image
        mask = np.zeros((H, W), dtype=np.float32)
        n_pts = random.randint(4, 6)
        cx, cy = random.randint(W // 4, 3 * W // 4), random.randint(H // 4, 3 * H // 4)
        pts = []
        for a in np.linspace(0, 2 * np.pi, n_pts, endpoint=False):
            r = random.uniform(0.25, 0.65) * min(H, W)
            pts.append([int(cx + r * np.cos(a)), int(cy + r * np.sin(a))])
        cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 1.0)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)
        atten = random.uniform(0.15, 0.40) if severity == "random" else 0.25
        out = out * (1.0 - (1.0 - atten) * mask[:, :, None])

    if mode == "oil":
        # Dark elongated oil-stain / tire-mark clutter (classic RGB false-positive trigger!)
        mask = np.zeros((H, W), dtype=np.float32)
        for _ in range(random.randint(3, 8)):
            p1 = (random.randint(0, W - 1), random.randint(0, H - 1))
            p2 = (random.randint(0, W - 1), random.randint(0, H - 1))
            thick = random.randint(4, 18)
            cv2.line(mask, p1, p2, 1.0, thickness=thick)
        mask = cv2.GaussianBlur(mask, (9, 9), 0)
        out = out * (1.0 - 0.72 * mask[:, :, None])

    if mode == "blur":
        k = random.choice([7, 9, 11])
        out = cv2.GaussianBlur(out, (k, k), 0)

    return np.clip(out, 0, 255).astype(np.uint8)


class RGBTCrackDataset(Dataset):
    def __init__(self, items, img_size=448, is_train=True, repeat=1, return_degraded=False):
        self.items = items
        self.img_size = img_size
        self.is_train = is_train
        self.repeat = max(1, int(repeat))
        self.return_degraded = return_degraded

    def __len__(self):
        return len(self.items) * self.repeat

    def _sync_augment(self, rgb, ir, mask):
        if random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
            ir  = np.ascontiguousarray(ir[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
        if random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[::-1, :])
            ir  = np.ascontiguousarray(ir[::-1, :])
            mask = np.ascontiguousarray(mask[::-1, :])
        k = random.randint(0, 3)
        if k > 0:
            rgb = np.ascontiguousarray(np.rot90(rgb, k))
            ir  = np.ascontiguousarray(np.rot90(ir, k))
            mask = np.ascontiguousarray(np.rot90(mask, k))

        scale = random.uniform(0.75, 1.25)
        nh = nw = max(32, int(round(self.img_size * scale)))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        ir  = cv2.resize(ir,  (nw, nh), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

        if nh < self.img_size or nw < self.img_size:
            ph, pw = max(0, self.img_size - nh), max(0, self.img_size - nw)
            rgb = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            ir  = cv2.copyMakeBorder(ir,  0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
            nh, nw = rgb.shape[:2]

        top = random.randint(0, nh - self.img_size)
        left = random.randint(0, nw - self.img_size)
        rgb = rgb[top:top + self.img_size, left:left + self.img_size]
        ir  = ir[top:top + self.img_size, left:left + self.img_size]
        mask = mask[top:top + self.img_size, left:left + self.img_size]

        # Mild independent photometric jitter on RGB & radiometric contrast jitter on IR
        if random.random() < 0.5:
            a, b = random.uniform(0.85, 1.15), random.uniform(-12, 12)
            rgb = np.clip(rgb.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        if random.random() < 0.5:
            a, b = random.uniform(0.85, 1.15), random.uniform(-10, 10)
            ir = np.clip(ir.astype(np.float32) * a + b, 0, 255).astype(np.uint8)

        return rgb, ir, mask

    @staticmethod
    def _norm(img_u8):
        x = (img_u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x.transpose(2, 0, 1)).float()

    def __getitem__(self, idx):
        it = self.items[idx % len(self.items)]
        rgb = cv2.cvtColor(cv2.imread(it["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        ir  = cv2.cvtColor(cv2.imread(it["ir"],  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        msk = (cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)

        if self.is_train:
            rgb, ir, msk = self._sync_augment(rgb, ir, msk)
        else:
            rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            ir  = cv2.resize(ir,  (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            msk = cv2.resize(msk, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        rgb_t = self._norm(rgb)
        ir_t  = self._norm(ir)
        msk_t = torch.from_numpy(msk).float().unsqueeze(0)

        if self.return_degraded:
            # 25% complete RGB blackout (T-only), 75% realistic shadow/dark/oil degradation
            if random.random() < 0.25:
                rgb_deg_t = torch.zeros_like(rgb_t)
            else:
                rgb_deg_t = self._norm(degrade_rgb_realistic(rgb, "random"))
            return rgb_t, ir_t, rgb_deg_t, msk_t, it["stem"]

        return rgb_t, ir_t, msk_t, it["stem"]
