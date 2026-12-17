import torch
import torch.nn as nn
import torch.nn.functional as F
from models.rgb_foundation import RGBCrackFoundation
from models.thermoplug_fs import (
    gn_act, FixedSpatialGradient, DSConvBlock, ThermalSideAdapter, AsymmetricDeArtifactFusion
)
from models.thermoplug_v3 import ZeroInitCrossModalCalib


class ZeroInitTokenAdapter(nn.Module):
    """
    Ultra-lightweight Zero-Initialized Bottleneck Adapter (rank=16) attached in parallel
    to frozen MiT-B2 Transformer blocks. Strictly bypassed (0.000000 diff) when thermal is None,
    enabling target-camera domain calibration with only 0.13M params and ZERO source forgetting!
    """
    def __init__(self, dim, rank=16, zero_init=True):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.act = nn.GELU()
        self.up = nn.Linear(rank, dim, bias=False)
        if zero_init:
            nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.act(self.down(x)))


class ThermoPlugFSFinal(nn.Module):
    """
    ThermoPlug-FS (Final Unified Architecture):
      - Stage-1 RGBCrackFoundation (27.00M) stays 100% FROZEN -> exact 0.00% source RGB forgetting!
      - Component 1: Zero-Init Target-Domain Token Adapters inside MiT-B2 blocks (0.13M, active only
        when target RGB-T plug-in is attached -> bridges camera/annotation domain shift without unfreezing).
      - Component 2: GroupNorm ThermalSideAdapter + 4-stage Radiometric-Spectral Asymmetric
        De-artifacting Fusion (ASDF: T->RGB suppression/rescue + RGB->T Sobel/Laplacian sharpening).
      - Component 3: Zero-Init Multi-Scale Cross-Modal Decoder Calibration (CMDC) + H/2 HR Refiner.
      Total trainable parameters: ~0.56M (~2.0% of total; 110x fewer than CMX-B2 / IRFusionFormer!).
    """
    def __init__(
        self,
        rgb_foundation_ckpt=None,
        t_dims=(32, 48, 64, 96),
        rank=32,
        enc_adapter_rank=16,
        freeze_rgb=True,
        use_enc_adapter=True,
        use_grad_sharp=True,
        use_rad_suppress=True,
        zero_init=True,
        use_cmdc=True,
        use_hr_refiner=True,
    ):
        super().__init__()
        self.freeze_rgb = freeze_rgb
        self.use_enc_adapter = use_enc_adapter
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

        # Component 1: Zero-Init Token Adapters per frozen MiT-B2 block (0.13M params total!)
        rgb_dims = self.rgb_net.encoder.out_channels  # [64, 128, 320, 512]
        depths = [len(stage[1]) for stage in self.rgb_net.encoder.layers]  # [3, 4, 6, 3]
        self.enc_adapters = nn.ModuleList([
            nn.ModuleList([ZeroInitTokenAdapter(rgb_dims[s], rank=enc_adapter_rank, zero_init=zero_init) for _ in range(depths[s])])
            for s in range(4)
        ])

        # Component 2: ThermalSideAdapter + 4-stage ASDF
        self.grad_extractor = FixedSpatialGradient()
        self.thermal_adapter = ThermalSideAdapter(in_ch=3, dims=t_dims)
        self.asdf_blocks = nn.ModuleList([
            AsymmetricDeArtifactFusion(
                rgb_dims[i], t_dims[i], rank=rank,
                use_grad_sharp=use_grad_sharp,
                use_rad_suppress=use_rad_suppress,
                zero_init=zero_init,
            )
            for i in range(4)
        ])

        # Component 3: Zero-Init CMDC across frozen FPN stages + H/2 HR Refiner
        self.cmdc_blocks = nn.ModuleList([
            ZeroInitCrossModalCalib(192, rank, mid_dim=64, zero_init=zero_init)
            for _ in range(4)
        ])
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

    def _encode_rgb_adapted(self, rgb):
        x = rgb
        outs = []
        for s, (patch_embed, blocks, norm) in enumerate(self.rgb_net.encoder.layers):
            x, hw_shape = patch_embed(x)
            for b, blk in enumerate(blocks):
                h = blk(x, hw_shape)
                if self.use_enc_adapter:
                    h = h + self.enc_adapters[s][b](x)
                x = h
            x = norm(x)
            B, N, C = x.shape
            H_s, W_s = hw_shape
            x = x.transpose(1, 2).reshape(B, C, H_s, W_s).contiguous()
            outs.append(x)
        return outs

    def _decode_with_cmdc(self, feats, rgb_img, t_sharps):
        dec = self.rgb_net.decoder
        f1, f2, f3, f4 = feats
        H, W = rgb_img.shape[2], rgb_img.shape[3]

        p4 = dec.lat4(f4)
        if self.use_cmdc: p4 = self.cmdc_blocks[3](p4, t_sharps[3])
        p3 = dec.smooth3(dec.lat3(f3) + F.interpolate(p4, size=f3.shape[2:], mode="bilinear", align_corners=False))
        if self.use_cmdc: p3 = self.cmdc_blocks[2](p3, t_sharps[2])
        p2 = dec.smooth2(dec.lat2(f2) + F.interpolate(p3, size=f2.shape[2:], mode="bilinear", align_corners=False))
        if self.use_cmdc: p2 = self.cmdc_blocks[1](p2, t_sharps[1])
        p1 = dec.smooth1(dec.lat1(f1) + F.interpolate(p2, size=f1.shape[2:], mode="bilinear", align_corners=False))
        if self.use_cmdc: p1 = self.cmdc_blocks[0](p1, t_sharps[0])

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
        # Exact lossless source-domain RGB-only fallback when plug-in is detached (thermal=None)
        if thermal is None:
            with torch.no_grad():
                rgb_feats = self.rgb_net.encoder(rgb)
                logits_rgb, dec_feat_rgb = self.rgb_net.decoder(rgb_feats, rgb)
            if return_aux:
                return logits_rgb, {"dec_feat_rgb": dec_feat_rgb}
            return logits_rgb

        # Active RGB-T Plug-In Mode
        rgb_feats = self._encode_rgb_adapted(rgb)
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
            f_raw = self.rgb_net.encoder(rgb)
            _, dec_feat_rgb_only = self.rgb_net.decoder(f_raw, rgb)
        return logits, {
            "rad_gates": rad_gates,
            "grad_rgb": grad_rgb,
            "delta_logits": delta_logits,
            "t_proto_feat": t_proto_feat,
            "dec_feat_rgb": dec_feat_rgb_only,
            "aux_t_logits": aux_t_logits,
        }
