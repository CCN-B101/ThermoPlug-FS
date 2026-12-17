import torch
import torch.nn as nn
import torch.nn.functional as F
from models.rgb_foundation import RGBCrackFoundation


def gn_act(ch, groups=8):
    g = min(groups, ch)
    while ch % g != 0:
        g -= 1
    return nn.Sequential(nn.GroupNorm(g, ch), nn.GELU())


class FixedSpatialGradient(nn.Module):
    """Parameter-free spatial high-frequency gradient extractor (Sobel + Laplacian magnitude)."""
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3) / 4.0
        ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3) / 4.0
        kl = torch.tensor([[0., -1., 0.], [-1., 4., -1.], [0., -1., 0.]]).view(1, 1, 3, 3) / 4.0
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        self.register_buffer("kl", kl)

    def forward(self, rgb):
        gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        gx = F.conv2d(gray, self.kx, padding=1)
        gy = F.conv2d(gray, self.ky, padding=1)
        gl = F.conv2d(gray, self.kl, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        return torch.cat([mag, gl.abs()], dim=1)


class DSConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm_act = gn_act(out_ch)

    def forward(self, x):
        return self.norm_act(self.pw(self.dw(x)))


class ThermalSideAdapter(nn.Module):
    def __init__(self, in_ch=3, dims=(32, 48, 64, 96)):
        super().__init__()
        self.dims = dims
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, dims[0], kernel_size=3, stride=2, padding=1, bias=False),
            gn_act(dims[0]),
            DSConvBlock(dims[0], dims[0], stride=2),
        )
        self.s1 = DSConvBlock(dims[0], dims[0], stride=1)
        self.s2 = nn.Sequential(DSConvBlock(dims[0], dims[1], stride=2), DSConvBlock(dims[1], dims[1], stride=1))
        self.s3 = nn.Sequential(DSConvBlock(dims[1], dims[2], stride=2), DSConvBlock(dims[2], dims[2], stride=1))
        self.s4 = nn.Sequential(DSConvBlock(dims[2], dims[3], stride=2), DSConvBlock(dims[3], dims[3], stride=1))

    def forward(self, thermal):
        t1 = self.s1(self.stem(thermal))
        t2 = self.s2(t1)
        t3 = self.s3(t2)
        t4 = self.s4(t3)
        return [t1, t2, t3, t4]


class AsymmetricDeArtifactFusion(nn.Module):
    def __init__(self, rgb_ch, t_ch, rank=32, use_grad_sharp=True, use_rad_suppress=True, zero_init=True):
        super().__init__()
        self.use_grad_sharp = use_grad_sharp
        self.use_rad_suppress = use_rad_suppress

        self.rgb_down = nn.Sequential(nn.Conv2d(rgb_ch, rank, 1, bias=False), gn_act(rank))
        in_t = t_ch + (2 if use_grad_sharp else 0)
        self.t_sharp = nn.Sequential(
            nn.Conv2d(in_t, rank, 3, padding=1, bias=False),
            gn_act(rank),
            DSConvBlock(rank, rank, stride=1),
        )
        self.rad_gate_head = nn.Sequential(
            nn.Conv2d(rank * 3, rank, 1, bias=False),
            gn_act(rank),
            nn.Conv2d(rank, 1, 1, bias=True),
        )
        self.t_up = nn.Conv2d(rank, rgb_ch, 1, bias=False)
        self.suppress_proj = nn.Conv2d(rank, rgb_ch, 1, bias=False)

        init_val = 0.0 if zero_init else 0.1
        self.gamma_inject = nn.Parameter(torch.full((1, rgb_ch, 1, 1), init_val))
        self.beta_suppress = nn.Parameter(torch.full((1, rgb_ch, 1, 1), init_val))

    def forward(self, f_rgb, f_t, grad_rgb):
        r_low = self.rgb_down(f_rgb)
        if self.use_grad_sharp:
            g_l = F.interpolate(grad_rgb, size=f_rgb.shape[2:], mode="bilinear", align_corners=False)
            t_in = torch.cat([f_t, g_l], dim=1)
        else:
            t_in = f_t
        t_sharp = self.t_sharp(t_in)

        diff = (t_sharp - r_low).abs()
        rad_gate = torch.sigmoid(self.rad_gate_head(torch.cat([r_low, t_sharp, diff], dim=1)))

        delta_inject = self.gamma_inject * (rad_gate * self.t_up(t_sharp))
        if self.use_rad_suppress:
            delta_suppress = self.beta_suppress * ((1.0 - rad_gate) * self.suppress_proj(r_low))
            f_fused = f_rgb + delta_inject - delta_suppress
        else:
            f_fused = f_rgb + delta_inject
        return f_fused, t_sharp, rad_gate


class ThermoPlugFS(nn.Module):
    def __init__(
        self,
        rgb_foundation_ckpt=None,
        t_dims=(32, 48, 64, 96),
        rank=32,
        freeze_rgb=True,
        use_grad_sharp=True,
        use_rad_suppress=True,
        zero_init=True,
        use_hr_refiner=True,
    ):
        super().__init__()
        self.freeze_rgb = freeze_rgb
        self.use_grad_sharp = use_grad_sharp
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

        rgb_dims = self.rgb_net.encoder.out_channels
        self.asdf_blocks = nn.ModuleList([
            AsymmetricDeArtifactFusion(
                rgb_dims[i], t_dims[i], rank=rank,
                use_grad_sharp=use_grad_sharp,
                use_rad_suppress=use_rad_suppress,
                zero_init=zero_init,
            )
            for i in range(4)
        ])

        hr_in = rank + 64 + (2 if use_grad_sharp else 0)
        self.hr_thermal_proj = nn.Sequential(
            nn.Conv2d(hr_in, 64, kernel_size=3, padding=1, bias=False),
            gn_act(64),
            DSConvBlock(64, 32, stride=1),
        )
        self.hr_delta_head = nn.Conv2d(32, 1, kernel_size=1)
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

        logits_base, dec_feat_fused = self.rgb_net.decoder(fused_feats, rgb)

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
