import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights

from models.mit_b2 import MixVisionTransformerB2
from models.rgb_foundation import RGBCrackFoundation, ConvBNReLU


class SegFormerMLPDecoder(nn.Module):
    def __init__(self, in_channels=(64, 128, 320, 512), embed_dim=256):
        super().__init__()
        self.projs = nn.ModuleList([nn.Conv2d(c, embed_dim, 1) for c in in_channels])
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, 1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(embed_dim, 1, 1),
        )

    def forward(self, feats, out_size):
        h1, w1 = feats[0].shape[2], feats[0].shape[3]
        ups = [
            F.interpolate(p(f), size=(h1, w1), mode="bilinear", align_corners=False)
            for p, f in zip(self.projs, feats)
        ]
        logits = self.fuse(torch.cat(ups, dim=1))
        return F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)


class SegFormerB2RGB(nn.Module):
    """Canonical RGB-only SegFormer-B2 baseline."""
    def __init__(self, imagenet_ckpt=None, stage1_ckpt=None):
        super().__init__()
        self.encoder = MixVisionTransformerB2(in_channels=3, drop_path_rate=0.1)
        if stage1_ckpt is not None:
            ckpt = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
            self.encoder.load_state_dict(enc_sd, strict=True)
        elif imagenet_ckpt is not None:
            self.encoder.load_imagenet_pretrained(imagenet_ckpt)
        self.decoder = SegFormerMLPDecoder(self.encoder.out_channels, embed_dim=256)

    def forward(self, rgb, thermal=None):
        feats = self.encoder(rgb)
        return self.decoder(feats, out_size=rgb.shape[2:])


class EarlyFusionB2(nn.Module):
    """6-channel RGB+T Early Fusion built on Stage-1 RGBCrackFoundation."""
    def __init__(self, stage1_ckpt=None, imagenet_ckpt=None):
        super().__init__()
        self.net = RGBCrackFoundation(pretrained_path=imagenet_ckpt if stage1_ckpt is None else None)
        if stage1_ckpt is not None:
            ckpt = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            self.net.load_state_dict(sd, strict=True)

        # Expand encoder patch_embed0 & decoder detail_stem first conv from 3 -> 6 channels
        old_enc = self.net.encoder.layers[0][0].projection
        new_enc = nn.Conv2d(6, old_enc.out_channels, kernel_size=old_enc.kernel_size,
                            stride=old_enc.stride, padding=old_enc.padding, bias=(old_enc.bias is not None))
        with torch.no_grad():
            new_enc.weight[:, :3].copy_(old_enc.weight)
            new_enc.weight[:, 3:].zero_()
            if old_enc.bias is not None:
                new_enc.bias.copy_(old_enc.bias)
        self.net.encoder.layers[0][0].projection = new_enc

        old_det = self.net.decoder.detail_stem[0].block[0]
        new_det = nn.Conv2d(6, old_det.out_channels, kernel_size=old_det.kernel_size,
                            stride=old_det.stride, padding=old_det.padding, bias=False)
        with torch.no_grad():
            new_det.weight[:, :3].copy_(old_det.weight)
            new_det.weight[:, 3:].zero_()
        self.net.decoder.detail_stem[0].block[0] = new_det

    def forward(self, rgb, thermal=None):
        if thermal is None:
            thermal = torch.zeros_like(rgb)
        x6 = torch.cat([rgb, thermal], dim=1)
        return self.net(x6)


class CMFRM(nn.Module):
    """Cross-Modal Feature Rectification Module (CMX, IEEE TITS 2023)."""
    def __init__(self, dim, reduction=4):
        super().__init__()
        mid = max(16, dim // reduction)
        self.ch_mlp = nn.Sequential(
            nn.Linear(dim * 4, mid), nn.ReLU(inplace=True), nn.Linear(mid, dim * 2), nn.Sigmoid()
        )
        self.sp_conv = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1), nn.ReLU(inplace=True), nn.Conv2d(dim, 2, 1), nn.Sigmoid()
        )
        self.lambda_c = 0.5
        self.lambda_s = 0.5

    def forward(self, x1, x2):
        B, C, H, W = x1.shape
        cat = torch.cat([x1, x2], dim=1)
        avg_p = F.adaptive_avg_pool2d(cat, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(cat, 1).flatten(1)
        cw = self.ch_mlp(torch.cat([avg_p, max_p], dim=1)).view(B, 2, C, 1, 1)
        sw = self.sp_conv(cat)
        out1 = x1 + self.lambda_c * cw[:, 1] * x2 + self.lambda_s * sw[:, 1:2] * x2
        out2 = x2 + self.lambda_c * cw[:, 0] * x1 + self.lambda_s * sw[:, 0:1] * x1
        return out1, out2


class CMXFFM(nn.Module):
    """Feature Fusion Module with efficient spatial-reduced cross-attention (CMX)."""
    def __init__(self, dim, num_heads=4, sr_ratio=4):
        super().__init__()
        self.sr_ratio = sr_ratio
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn12 = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.attn21 = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        if sr_ratio > 1:
            self.sr1 = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.sr2 = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
        self.fuse = ConvBNReLU(dim * 2, dim, k=3, p=1)

    def forward(self, x1, x2):
        B, C, H, W = x1.shape
        q1 = self.norm1(x1.flatten(2).transpose(1, 2))
        q2 = self.norm2(x2.flatten(2).transpose(1, 2))
        if self.sr_ratio > 1:
            kv1 = self.norm1(self.sr1(x1).flatten(2).transpose(1, 2))
            kv2 = self.norm2(self.sr2(x2).flatten(2).transpose(1, 2))
        else:
            kv1, kv2 = q1, q2
        a1, _ = self.attn12(q1, kv2, kv2, need_weights=False)
        a2, _ = self.attn21(q2, kv1, kv1, need_weights=False)
        f1 = (q1 + a1).transpose(1, 2).reshape(B, C, H, W)
        f2 = (q2 + a2).transpose(1, 2).reshape(B, C, H, W)
        return self.fuse(torch.cat([f1, f2], dim=1))


class CMXB2(nn.Module):
    """CMX (Zhang et al., IEEE TITS 2023): Dual MiT-B2 + CM-FRM + Cross-Attention FFM."""
    def __init__(self, imagenet_ckpt=None, stage1_ckpt=None):
        super().__init__()
        self.rgb_enc = MixVisionTransformerB2(in_channels=3, drop_path_rate=0.1)
        self.ir_enc = MixVisionTransformerB2(in_channels=3, drop_path_rate=0.1)
        if imagenet_ckpt is not None:
            self.rgb_enc.load_imagenet_pretrained(imagenet_ckpt)
            self.ir_enc.load_imagenet_pretrained(imagenet_ckpt)
        if stage1_ckpt is not None:
            ckpt = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
            self.rgb_enc.load_state_dict(enc_sd, strict=True)

        dims = self.rgb_enc.out_channels
        heads = [1, 2, 5, 8]
        srs = [8, 4, 2, 1]
        self.frms = nn.ModuleList([CMFRM(dims[i]) for i in range(4)])
        self.ffms = nn.ModuleList([CMXFFM(dims[i], num_heads=heads[i], sr_ratio=srs[i]) for i in range(4)])
        self.decoder = SegFormerMLPDecoder(dims, embed_dim=256)

    def forward(self, rgb, thermal=None):
        if thermal is None:
            thermal = torch.zeros_like(rgb)
        r_feats = self.rgb_enc(rgb)
        t_feats = self.ir_enc(thermal)
        fused = []
        for i in range(4):
            r_rect, t_rect = self.frms[i](r_feats[i], t_feats[i])
            fused.append(self.ffms[i](r_rect, t_rect))
        return self.decoder(fused, out_size=rgb.shape[2:])


class IRFusionFormerBaseline(nn.Module):
    """
    Faithful IRFusionFormer baseline (MiT-B2 RGB + ResNet-34 Infrared + Multi-Scale Cross-Attention
    Fusion + SegFormer MLP Decoder, matching sheauhuu/IRFusionFormer architecture).
    """
    def __init__(self, imagenet_ckpt=None, stage1_ckpt=None):
        super().__init__()
        self.rgb_enc = MixVisionTransformerB2(in_channels=3, drop_path_rate=0.1)
        if imagenet_ckpt is not None:
            self.rgb_enc.load_imagenet_pretrained(imagenet_ckpt)
        if stage1_ckpt is not None:
            ckpt = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
            self.rgb_enc.load_state_dict(enc_sd, strict=True)

        res = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        self.ir_stem = nn.Sequential(res.conv1, res.bn1, res.relu, res.maxpool)
        self.ir_stages = nn.ModuleList([res.layer1, res.layer2, res.layer3, res.layer4])
        ir_dims = [64, 128, 256, 512]
        rgb_dims = self.rgb_enc.out_channels  # [64, 128, 320, 512]

        self.ir_align = nn.ModuleList([ConvBNReLU(ir_dims[i], rgb_dims[i], k=1, p=0) for i in range(4)])
        heads = [1, 2, 5, 8]
        srs = [8, 4, 2, 1]
        self.cross_fuse = nn.ModuleList([CMXFFM(rgb_dims[i], num_heads=heads[i], sr_ratio=srs[i]) for i in range(4)])
        self.decoder = SegFormerMLPDecoder(rgb_dims, embed_dim=256)

    def forward(self, rgb, thermal=None):
        if thermal is None:
            thermal = torch.zeros_like(rgb)
        r_feats = self.rgb_enc(rgb)
        x = self.ir_stem(thermal)
        fused = []
        for i in range(4):
            x = self.ir_stages[i](x)
            t_i = self.ir_align[i](x)
            if t_i.shape[2:] != r_feats[i].shape[2:]:
                t_i = F.interpolate(t_i, size=r_feats[i].shape[2:], mode="bilinear", align_corners=False)
            fused.append(self.cross_fuse[i](r_feats[i], t_i))
        return self.decoder(fused, out_size=rgb.shape[2:])


class MDSSegNetRGB(nn.Module):
    """Exact published MDSSegNet (Chang et al., Measurement 2026) wrapped for binary crack logits."""
    def __init__(self, pretrained_backbone=True):
        super().__init__()
        if "/home/test/CCN/SCDN" not in sys.path:
            sys.path.insert(0, "/home/test/CCN/SCDN")
        from model.ML_Mutil import MLiteUNet
        self.net = MLiteUNet(n_classes=2, aux_mode="eval", pretrained_backbone=False)
        if pretrained_backbone:
            from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
            tv_sd = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1).features.state_dict()
            # Map torchvision features weights cleanly by index/shape into SCDN MobileNetV2
            dst = self.net.context.backbone.features
            src_vals = list(tv_sd.values())
            dst_sd = dst.state_dict()
            matched = 0
            for k, v in zip(dst_sd.keys(), src_vals):
                if dst_sd[k].shape == v.shape:
                    dst_sd[k] = v
                    matched += 1
            dst.load_state_dict(dst_sd, strict=True)

    def forward(self, rgb, thermal=None):
        out = self.net(rgb)
        if isinstance(out, tuple):
            out = out[0]
        # Convert 2-class softmax logits -> equivalent 1-channel foreground logit (c1 - c0)
        return out[:, 1:2] - out[:, 0:1]
