import json
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from collections import Counter

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_rgb_and_mask(img_path: str, mask_path: str):
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {mask_path}")
    mask = (mask > 127).astype(np.uint8)
    return img, mask


class RGBCrackDataset(Dataset):
    def __init__(self, items, img_size=448, is_train=True):
        self.items = items
        self.img_size = img_size
        self.is_train = is_train

    def __len__(self):
        return len(self.items)

    def _augment(self, img, mask):
        # 1. Random horizontal & vertical flips
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[::-1, :])
            mask = np.ascontiguousarray(mask[::-1, :])

        # 2. Random 90-degree rotation
        k = random.randint(0, 3)
        if k > 0:
            img = np.ascontiguousarray(np.rot90(img, k))
            mask = np.ascontiguousarray(np.rot90(mask, k))

        # 3. Random scale + crop/pad around img_size
        H, W = img.shape[:2]
        scale = random.uniform(0.75, 1.25)
        nh, nw = max(32, int(round(self.img_size * scale))), max(32, int(round(self.img_size * scale)))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

        if nh < self.img_size or nw < self.img_size:
            pad_h = max(0, self.img_size - nh)
            pad_w = max(0, self.img_size - nw)
            img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
            nh, nw = img.shape[:2]

        top = random.randint(0, nh - self.img_size)
        left = random.randint(0, nw - self.img_size)
        img = img[top:top + self.img_size, left:left + self.img_size]
        mask = mask[top:top + self.img_size, left:left + self.img_size]

        # 4. Mild photometric jitter (brightness, contrast, gamma)
        if random.random() < 0.6:
            alpha = random.uniform(0.8, 1.2)
            beta = random.uniform(-18, 18)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if random.random() < 0.3:
            gamma = random.uniform(0.8, 1.25)
            lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
            img = cv2.LUT(img, lut)

        return img, mask

    def __getitem__(self, idx):
        it = self.items[idx]
        img, mask = read_rgb_and_mask(it["image"], it["mask"])

        if self.is_train:
            img, mask = self._augment(img, mask)
        else:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        img = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(img.transpose(2, 0, 1)).float()
        mask_t = torch.from_numpy(mask).float().unsqueeze(0)  # (1, H, W)
        return img_t, mask_t, it["dataset"]


def build_balanced_sampler(items, power=0.5):
    """Square-root balanced sampling so smaller corpora (e.g. DeepCrack) are well represented."""
    counts = Counter(it["dataset"] for it in items)
    weights = [1.0 / (counts[it["dataset"]] ** power) for it in items]
    return WeightedRandomSampler(weights=weights, num_samples=len(items), replacement=True)
