import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.thermoplug_fs import FixedSpatialGradient, ThermalSideAdapter, AsymmetricDeArtifactFusion, gn_act, DSConvBlock
from models.baselines_rgbt import MDSSegNetRGB


class MDSSegNetThermoPlug(nn.Module):
    """
    Backbone-Agnostic Plug-and-Play Validation:
      Attaches the EXACT same Zero-Init Thermal Adapter + ASDF onto the frozen published
      MDSSegNet (Measurement, 2026) CNN backbone, proving 0.00% RGB-only forgetting and
      rapid few-shot RGB-T gains on CNNs as well as Transformers.
    """
    def __init__(self, mdss_ckpt=None, t_dims=(32, 48, 64, 96), rank=32):
        super().__init__()
        self.rgb_net = MDSSegNetRGB(pretrained_backbone=(mdss_ckpt is None))
        if mdss_ckpt is not None:
            ckpt = torch.load(mdss_ckpt, map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            self.rgb_net.load_state_dict(sd, strict=True)

        for p in self.rgb_net.parameters():
            p.requires_grad = False
        self.rgb_net.eval()

        # MDSSegNet context branch (ls1..ls4) all output 128 channels at {1/4, 1/8, 1/16, 1/32}
        self.grad_extractor = FixedSpatialGradient()
        self.thermal_adapter = ThermalSideAdapter(in_ch=3, dims=t_dims)
        self.asdf_blocks = nn.ModuleList([
            AsymmetricDeArtifactFusion(128, t_dims[i], rank=rank) for i in range(4)
        ])

        # Zero-init residual boundary refiner at 1/4 resolution (matching MDSSegNet s2)
        self.hr_proj = nn.Sequential(
            nn.Conv2d(256 + rank + 2, 64, kernel_size=3, padding=1, bias=False),
            gn_act(64),
            DSConvBlock(64, 32, stride=1),
        )
        self.hr_delta_head = nn.Conv2d(32, 1, kernel_size=1)
        nn.init.zeros_(self.hr_delta_head.weight)
        nn.init.zeros_(self.hr_delta_head.bias)

        self.t_proto_proj = nn.Sequential(
            nn.Conv2d(rank * 2, 64, 1, bias=False), gn_act(64), nn.Conv2d(64, 64, 1, bias=False)
        )
        self.rgb_proto_proj = nn.Conv2d(256, 64, 1, bias=False)
        self.aux_t_head = nn.Conv2d(64, 1, 1)

    def train(self, mode=True):
        super().train(mode)
        self.rgb_net.eval()
        return self

    def _decode_mds(self, detail_feats, ctx_feats, size):
        _, f2, f3, f4, f5_main, f5 = detail_feats
        ls1, ls2, ls3, ls4 = ctx_feats
        m = self.rgb_net.net
        c_for_s5 = F.interpolate(ls4, size=f5_main.shape[-2:], mode="bilinear", align_corners=False)
        s5 = m.fuse_s5(f5_main, c_for_s5, prev_fused=f5)
        s4 = m.fuse_s4(f4, ls3, prev_fused=s5)
        s3 = m.fuse_s3(f3, ls2, prev_fused=s4)
        s2 = m.fuse_s2(f2, ls1, prev_fused=s3)
        out2 = m.head_s2(s2, size=size)
        return out2[:, 1:2] - out2[:, 0:1], s2

    def forward(self, rgb, thermal=None, return_aux=False):
        H, W = rgb.shape[2], rgb.shape[3]
        with torch.no_grad():
            detail_feats = self.rgb_net.net.detail(rgb)
            ctx_feats = list(self.rgb_net.net.context(rgb))

        if thermal is None:
            with torch.no_grad():
                logits_rgb, _ = self._decode_mds(detail_feats, ctx_feats, (H, W))
            return logits_rgb

        grad_rgb = self.grad_extractor(rgb)
        t_feats = self.thermal_adapter(thermal)

        fused_ctx, t_sharps, rad_gates = [], [], []
        for i in range(4):
            t_aligned = t_feats[i]
            if t_aligned.shape[2:] != ctx_feats[i].shape[2:]:
                t_aligned = F.interpolate(t_aligned, size=ctx_feats[i].shape[2:], mode="bilinear", align_corners=False)
            c_i, ts_i, g_i = self.asdf_blocks[i](ctx_feats[i], t_aligned, grad_rgb)
            fused_ctx.append(c_i)
            t_sharps.append(ts_i)
            rad_gates.append(g_i)

        logits_base, s2_fused = self._decode_mds(detail_feats, fused_ctx, (H, W))

        h4, w4 = s2_fused.shape[2], s2_fused.shape[3]
        t1_up = F.interpolate(t_sharps[0], size=(h4, w4), mode="bilinear", align_corners=False)
        g_h4 = F.interpolate(grad_rgb, size=(h4, w4), mode="bilinear", align_corners=False)
        hr_feat = self.hr_proj(torch.cat([s2_fused, t1_up, g_h4], dim=1))
        delta_logits = F.interpolate(self.hr_delta_head(hr_feat), size=(H, W), mode="bilinear", align_corners=False)
        logits = logits_base + delta_logits

        if not return_aux:
            return logits

        t2_up = F.interpolate(t_sharps[1], size=(h4, w4), mode="bilinear", align_corners=False)
        t_proto_feat = self.t_proto_proj(torch.cat([t1_up, t2_up], dim=1))
        aux_t_logits = F.interpolate(self.aux_t_head(t_proto_feat), size=(H, W), mode="bilinear", align_corners=False)
        with torch.no_grad():
            _, s2_rgb = self._decode_mds(detail_feats, ctx_feats, (H, W))
            dec_feat_rgb = s2_rgb[:, :64]  # deterministic frozen slice
        return logits, {
            "rad_gates": rad_gates,
            "t_proto_feat": t_proto_feat,
            "dec_feat_rgb": dec_feat_rgb,
            "aux_t_logits": aux_t_logits,
        }
