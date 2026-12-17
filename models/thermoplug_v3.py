import torch
import torch.nn as nn
import torch.nn.functional as F
from models.rgb_foundation import RGBCrackFoundation
from models.thermoplug_fs import (
    gn_act, FixedSpatialGradient, DSConvBlock, ThermalSideAdapter, AsymmetricDeArtifactFusion
)


class ZeroInitCrossModalCalib(nn.Module):
    """
    Zero-Initialized Multi-Scale Cross-Modal Decoder Calibration (CMDC):
      Adapts frozen Stage-1 decoder pyramid features to target RGB-T crack granularity
      and thermal-conditioned boundary refinement without modifying any frozen RGB weight.
    """
    def __init__(self, fpn_dim, t_rank, mid_dim=64, zero_init=True):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(fpn_dim + t_rank, mid_dim, kernel_size=1, bias=False),
            gn_act(mid_dim),
            DSConvBlock(mid_dim, mid_dim, stride=1),
            nn.Conv2d(mid_dim, fpn_dim, kernel_size=1, bias=False),
        )
        self.scale = nn.Parameter(torch.zeros(1, fpn_dim, 1, 1) if zero_init else torch.full((1, fpn_dim, 1, 1), 0.1))

    def forward(self, p_feat, t_sharp):
        if t_sharp.shape[2:] != p_feat.shape[2:]:
            t_sharp = F.interpolate(t_sharp, size=p_feat.shape[2:], mode="bilinear", align_corners=False)
        return p_feat + self.scale * self.proj(torch.cat([p_feat, t_sharp], dim=1))


class ThermoPlugFSv3(nn.Module):
    """
    ThermoPlug-FS (Upgraded Multi-Scale Decoder-Coupled Architecture):
      - Stage-1 RGBCrackFoundation (encoder + decoder) stays 100% FROZEN -> exact 0.00% source forgetting.
      - Module 1: Lightweight GroupNorm ThermalSideAdapter + Zero-Init ASDF at all 4 encoder scales.
      - Module 2: Zero-Init Cross-Modal Decoder Calibration (CMDC) across frozen FPN stages + H/2
        high-resolution boundary sharpening head (only ~1.05M trainable params, ~3.7% of total!).
    """
    def __init__(
        self,
        rgb_foundation_ckpt=None,
        t_dims=(32, 48, 64, 96),
        rank=32,
        freeze_rgb=True,
        use_grad_sharp=True,
        use_rad_suppress=True,
        zero_init=True,
        use_cmdc=True,
        use_hr_refiner=True,
    ):
        super().__init__()
        self.freeze_rgb = freeze_rgb
        self.use_grad_sharp = use_grad_sharp
        self.use_cmdc = use_cmdc
        self.use_hr_refiner = use_hr_refiner

        self.rgb_net = RGBCrackFoundation(pretrained_path=None, drop_path_rate=0.0)
        if rgb_foundation_ckpt is not None:
            ckpt = torch.load(rgb_foundation_ckpt, map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            self.rgb_net.load_state_dict(sd, strict=True)

        if freeze_rgb:
            for p in self.rgb_net.parameters():
                p.requires_grad = False
            self.rgb_net.eval()

        self.grad_extractor = FixedSpatialGradient()
        self.thermal_adapter = ThermalSideAdapter(in_ch=3, dims=t_dims)

        rgb_dims = self.rgb_net.encoder.out_channels  # [64, 128, 320, 512]
        self.asdf_blocks = nn.ModuleList([
            AsymmetricDeArtifactFusion(
                rgb_dims[i], t_dims[i], rank=rank,
                use_grad_sharp=use_grad_sharp,
                use_rad_suppress=use_rad_suppress,
                zero_init=zero_init,
            )
            for i in range(4)
        ])

        # Multi-scale Zero-Init Cross-Modal Decoder Calibration (fpn_dim=192)
        fpn_dim = 192
        self.cmdc_blocks = nn.ModuleList([
            ZeroInitCrossModalCalib(fpn_dim, rank, mid_dim=64, zero_init=zero_init)
            for _ in range(4)
        ])

        # High-resolution (1/2) boundary-sharpened residual refiner (2-block residual + zero-init head)
        hr_in = 64 + rank + (2 if use_grad_sharp else 0)
        self.hr_thermal_proj = nn.Sequential(
            nn.Conv2d(hr_in, 64, kernel_size=3, padding=1, bias=False),
            gn_act(64),
            DSConvBlock(64, 64, stride=1),
            DSConvBlock(64, 48, stride=1),
        )
        self.hr_delta_head = nn.Conv2d(48, 1, kernel_size=1)
        if zero_init:
            nn.init.zeros_(self.hr_delta_head.weight)
            nn.init.zeros_(self.hr_delta_head.bias)

        self.t_proto_proj = nn.Sequential(
            nn.Conv2d(rank * 2, 64, kernel_size=1, bias=False),
            gn_act(64),
            nn.Conv2d(64, 64, kernel_size=1, bias=False),
        )
        self.aux_t_head = nn.Conv2d(64, 1, kernel_size=1)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_rgb:
            self.rgb_net.eval()
        return self

    def _decode_with_cmdc(self, feats, rgb_img, t_sharps):
        dec = self.rgb_net.decoder
        f1, f2, f3, f4 = feats
        H, W = rgb_img.shape[2], rgb_img.shape[3]

        p4 = dec.lat4(f4)
        if self.use_cmdc:
            p4 = self.cmdc_blocks[3](p4, t_sharps[3])

        p3 = dec.smooth3(dec.lat3(f3) + F.interpolate(p4, size=f3.shape[2:], mode="bilinear", align_corners=False))
        if self.use_cmdc:
            p3 = self.cmdc_blocks[2](p3, t_sharps[2])

        p2 = dec.smooth2(dec.lat2(f2) + F.interpolate(p3, size=f2.shape[2:], mode="bilinear", align_corners=False))
        if self.use_cmdc:
            p2 = self.cmdc_blocks[1](p2, t_sharps[1])

        p1 = dec.smooth1(dec.lat1(f1) + F.interpolate(p2, size=f1.shape[2:], mode="bilinear", align_corners=False))
        if self.use_cmdc:
            p1 = self.cmdc_blocks[0](p1, t_sharps[0])

        h1, w1 = f1.shape[2], f1.shape[3]
        multi = torch.cat([
            p1,
            F.interpolate(p2, size=(h1, w1), mode="bilinear", align_corners=False),
            F.interpolate(p3, size=(h1, w1), mode="bilinear", align_corners=False),
            F.interpolate(p4, size=(h1, w1), mode="bilinear", align_corners=False),
        ], dim=1)
        fused_q4 = dec.fuse_all(multi)

        detail_h2 = dec.detail_stem(rgb_img)
        up_h2 = F.interpolate(fused_q4, size=detail_h2.shape[2:], mode="bilinear", align_corners=False)
        refined_h2 = dec.refine_half(torch.cat([up_h2, detail_h2], dim=1))
        logits_base = F.interpolate(dec.head(refined_h2), size=(H, W), mode="bilinear", align_corners=False)
        return logits_base, refined_h2

    def forward(self, rgb, thermal=None, return_aux=False):
        H, W = rgb.shape[2], rgb.shape[3]
        if self.freeze_rgb:
            with torch.no_grad():
                rgb_feats = self.rgb_net.encoder(rgb)
        else:
            rgb_feats = self.rgb_net.encoder(rgb)

        if thermal is None:
            if self.freeze_rgb:
                with torch.no_grad():
                    logits_rgb, dec_feat_rgb = self.rgb_net.decoder(rgb_feats, rgb)
            else:
                logits_rgb, dec_feat_rgb = self.rgb_net.decoder(rgb_feats, rgb)
            if return_aux:
                return logits_rgb, {"dec_feat_rgb": dec_feat_rgb}
            return logits_rgb

        grad_rgb = self.grad_extractor(rgb)
        t_feats = self.thermal_adapter(thermal)

        fused_feats, t_sharps, rad_gates = [], [], []
        for i in range(4):
            f_i, ts_i, g_i = self.asdf_blocks[i](rgb_feats[i], t_feats[i], grad_rgb)
            fused_feats.append(f_i)
            t_sharps.append(ts_i)
            rad_gates.append(g_i)

        logits_base, dec_feat_fused = self._decode_with_cmdc(fused_feats, rgb, t_sharps)

        h2, w2 = dec_feat_fused.shape[2], dec_feat_fused.shape[3]
        t1_up = F.interpolate(t_sharps[0], size=(h2, w2), mode="bilinear", align_corners=False)
        if self.use_hr_refiner:
            if self.use_grad_sharp:
                g_h2 = F.interpolate(grad_rgb, size=(h2, w2), mode="bilinear", align_corners=False)
                hr_in = torch.cat([dec_feat_fused, t1_up, g_h2], dim=1)
            else:
                hr_in = torch.cat([dec_feat_fused, t1_up], dim=1)
            hr_feat = self.hr_thermal_proj(hr_in)
            delta_logits = F.interpolate(self.hr_delta_head(hr_feat), size=(H, W), mode="bilinear", align_corners=False)
            logits = logits_base + delta_logits
        else:
            delta_logits = torch.zeros_like(logits_base)
            logits = logits_base

        if not return_aux:
            return logits

        t2_up = F.interpolate(t_sharps[1], size=(h2, w2), mode="bilinear", align_corners=False)
        t_proto_feat = self.t_proto_proj(torch.cat([t1_up, t2_up], dim=1))
        aux_t_logits = F.interpolate(self.aux_t_head(t_proto_feat), size=(H, W), mode="bilinear", align_corners=False)
        with torch.no_grad():
            _, dec_feat_rgb_only = self.rgb_net.decoder(rgb_feats, rgb)
        return logits, {
            "rad_gates": rad_gates,
            "grad_rgb": grad_rgb,
            "delta_logits": delta_logits,
            "t_proto_feat": t_proto_feat,
            "dec_feat_rgb": dec_feat_rgb_only,
            "aux_t_logits": aux_t_logits,
        }
