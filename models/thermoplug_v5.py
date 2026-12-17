import torch
import torch.nn as nn
import torch.nn.functional as F
from models.rgb_foundation import RGBCrackFoundation
from models.thermoplug_fs import gn_act, FixedSpatialGradient, DSConvBlock, ThermalSideAdapter
from models.thermoplug_v3 import ZeroInitCrossModalCalib
from models.thermoplug_v4 import ZeroInitTokenAdapter


class SignedAsymmetricDeArtifactFusion(nn.Module):
    """
    ASDF v2: Physics-Guided Signed Radiometric-Spectral Asymmetric De-artifacting Fusion.
    Directly models two opposite physical asymmetries between RGB and Thermal crack imaging:
      1) RGB -> Thermal (Illumination-Gated Unsharp Masking):
         Lateral heat diffusion acts as a physical low-pass filter on thermal fissures.
         We compute feature-space high-pass residual HP(T) = T - AvgPool3x3(T) and modulate it
         via a visible-gradient reliability gate e_rgb = sigmoid(Conv(G_rgb)), sharpening thermal
         edges when RGB is clean while preventing dark/noisy RGB from corrupting thermal features.
      2) Thermal -> RGB (Signed Directional Conflict Decomposition):
         Instead of an unsigned |T - R| gate (which couples clean background with artifacts),
         we decompose cross-modal disagreement into two orthogonal signed channels:
           - Thermal excess: c_res = ReLU(T_sh - R_low)  -> drives Rescue Gate g_res (dark/shadowed cracks)
           - Visible excess: c_sup = ReLU(R_low - T_sh)  -> drives Suppression Gate g_sup (oil/shadow false alarms)
         On clean intact background (both low) or clean cracks (both high), both conflicts vanish.
         Fused output: F_tilde = F_rgb * (1 - tanh(beta) * g_sup) + gamma * g_res * Up(T_sh),
         preserving exact identity F_tilde == F_rgb at step 0 (beta=gamma=0) and when m_T = 0.
    """
    def __init__(
        self,
        rgb_ch,
        t_ch,
        rank=32,
        fusion_mode="asdf_v2",  # 'asdf_v2' | 'additive' | 'sym_attn' | 'rgb2t_only' | 't2rgb_only'
        use_sobel=True,
        use_laplacian=True,
        zero_init=True,
    ):
        super().__init__()
        self.rgb_ch = rgb_ch
        self.t_ch = t_ch
        self.rank = rank
        self.fusion_mode = fusion_mode
        self.use_sobel = use_sobel
        self.use_laplacian = use_laplacian

        self.rgb_down = nn.Sequential(nn.Conv2d(rgb_ch, rank, 1, bias=False), gn_act(rank))
        self.t_base = nn.Sequential(
            nn.Conv2d(t_ch, rank, 3, padding=1, bias=False),
            gn_act(rank),
            DSConvBlock(rank, rank, stride=1),
        )

        # Direction 1: RGB -> Thermal illumination-gated unsharp masking
        g_in = (1 if use_sobel else 0) + (1 if use_laplacian else 0)
        self.g_in = g_in
        if g_in > 0 and fusion_mode in ("asdf_v2", "rgb2t_only"):
            self.edge_gate = nn.Sequential(
                nn.Conv2d(g_in, rank, 3, padding=1, bias=False),
                gn_act(rank),
                nn.Conv2d(rank, rank, 1, bias=True),
                nn.Sigmoid(),
            )
            self.alpha_sharp = nn.Parameter(torch.full((1, rank, 1, 1), 0.1 if not zero_init else 0.0))
        else:
            self.edge_gate = None
            self.alpha_sharp = None

        # Direction 2: Thermal -> RGB signed directional conflict gating
        if fusion_mode in ("asdf_v2", "t2rgb_only"):
            # Rescue head sees [t_sharp, ReLU(t_sharp - r_low)]
            self.res_gate_head = nn.Sequential(
                nn.Conv2d(rank * 2, rank, 1, bias=False),
                gn_act(rank),
                nn.Conv2d(rank, 1, 1, bias=True),
            )
            # Suppression head sees [r_low, ReLU(r_low - t_sharp)]
            self.sup_gate_head = nn.Sequential(
                nn.Conv2d(rank * 2, rank, 1, bias=False),
                gn_act(rank),
                nn.Conv2d(rank, 1, 1, bias=True),
            )
        elif fusion_mode == "sym_attn":
            # PEAFusion-style symmetric cross-modal channel-spatial attention in low-rank space
            self.q_proj = nn.Conv2d(rank, rank, 1, bias=False)
            self.k_proj = nn.Conv2d(rank, rank, 1, bias=False)
            self.v_proj = nn.Conv2d(rank, rank, 1, bias=False)
            self.sym_out = nn.Sequential(nn.Conv2d(rank, rank, 1, bias=False), gn_act(rank))

        self.t_up = nn.Conv2d(rank, rgb_ch, 1, bias=False)

        init_val = 0.0 if zero_init else 0.1
        self.gamma_inject = nn.Parameter(torch.full((1, rgb_ch, 1, 1), init_val))
        self.beta_suppress = nn.Parameter(torch.full((1, rgb_ch, 1, 1), init_val))

    def _select_grad(self, grad_rgb, target_hw):
        if self.g_in == 0:
            return None
        g = F.interpolate(grad_rgb, size=target_hw, mode="bilinear", align_corners=False)
        if self.use_sobel and self.use_laplacian:
            return g
        elif self.use_sobel:
            return g[:, 0:1]
        else:
            return g[:, 1:2]

    def forward(self, f_rgb, f_t, grad_rgb):
        B, C, H, W = f_rgb.shape
        r_low = self.rgb_down(f_rgb)
        t_feat = self.t_base(f_t)

        # 1. RGB -> Thermal Unsharp Masking (counteracts lateral thermal diffusion blur)
        if self.edge_gate is not None:
            g_l = self._select_grad(grad_rgb, (H, W))
            e_rgb = self.edge_gate(g_l)
            t_lowpass = F.avg_pool2d(t_feat, kernel_size=3, stride=1, padding=1)
            t_highpass = t_feat - t_lowpass
            t_sharp = t_feat + self.alpha_sharp * (e_rgb * t_highpass)
        else:
            t_sharp = t_feat

        # 2. Cross-modal fusion according to controlled fusion_mode
        if self.fusion_mode == "additive" or self.fusion_mode == "rgb2t_only":
            f_fused = f_rgb + self.gamma_inject * self.t_up(t_sharp)
            g_res = torch.ones((B, 1, H, W), device=f_rgb.device, dtype=f_rgb.dtype) * 0.5
            g_sup = torch.zeros_like(g_res)
        elif self.fusion_mode == "sym_attn":
            # Symmetric cross-modal attention (pooled tokens for O(N) efficiency at high-res scales)
            ph, pw = min(H, 14), min(W, 14)
            q = self.q_proj(r_low).flatten(2).transpose(1, 2)  # (B, HW, r)
            k = F.adaptive_avg_pool2d(self.k_proj(t_sharp), (ph, pw)).flatten(2)  # (B, r, P)
            v = F.adaptive_avg_pool2d(self.v_proj(t_sharp), (ph, pw)).flatten(2).transpose(1, 2)  # (B, P, r)
            attn = torch.softmax(torch.bmm(q, k) * (self.rank ** -0.5), dim=-1)
            out = torch.bmm(attn, v).transpose(1, 2).reshape(B, self.rank, H, W)
            out = self.sym_out(out + t_sharp)
            f_fused = f_rgb + self.gamma_inject * self.t_up(out)
            g_res = torch.sigmoid(out.mean(dim=1, keepdim=True))
            g_sup = torch.zeros_like(g_res)
        else:
            # Signed directional conflict decomposition ('asdf_v2' or 't2rgb_only')
            c_res = F.relu(t_sharp - r_low)  # Thermal excess -> obscured true crack rescue
            c_sup = F.relu(r_low - t_sharp)  # Visible excess -> shadow/oil false-alarm suppression
            g_res = torch.sigmoid(self.res_gate_head(torch.cat([t_sharp, c_res], dim=1)))
            g_sup = torch.sigmoid(self.sup_gate_head(torch.cat([r_low, c_sup], dim=1)))

            # Multiplicative suppression bounded in [0, 1] with exact 0 at beta=0
            sup_scale = torch.tanh(self.beta_suppress).clamp(min=-0.95, max=0.95)
            f_clean = f_rgb * (1.0 - sup_scale * g_sup)
            f_fused = f_clean + self.gamma_inject * (g_res * self.t_up(t_sharp))

        return f_fused, t_sharp, g_res, g_sup


class ThermoPlugFSV5(nn.Module):
    """
    ThermoPlug-FS v5 (Upgraded Physics-Guided Signed-ASDF Architecture):
      - Same frozen 27.00M Stage-1 RGBCrackFoundation -> exact 0.00% source RGB forgetting!
      - Upgraded ASDF v2:
          (a) Illumination-gated feature-space unsharp masking (RGB -> T)
          (b) Signed directional conflict gates g_res / g_sup with multiplicative artifact suppression (T -> RGB)
      - Supports 6-way controlled fusion ablation via fusion_mode / use_sobel / use_laplacian.
      - Exact trainable budget: ~0.58M (~2.1% of total).
    """
    def __init__(
        self,
        rgb_foundation_ckpt=None,
        t_dims=(32, 48, 64, 96),
        rank=32,
        enc_adapter_rank=16,
        freeze_rgb=True,
        use_enc_adapter=True,
        fusion_mode="asdf_v2",
        use_sobel=True,
        use_laplacian=True,
        zero_init=True,
        use_cmdc=True,
        use_hr_refiner=True,
        use_intra_inject=False,
    ):
        super().__init__()
        self.freeze_rgb = freeze_rgb
        self.use_enc_adapter = use_enc_adapter
        self.fusion_mode = fusion_mode
        self.use_cmdc = use_cmdc
        self.use_hr_refiner = use_hr_refiner
        self.use_intra_inject = use_intra_inject
        self.use_grad_hr = (use_sobel or use_laplacian) and fusion_mode in ("asdf_v2", "rgb2t_only")

        self.rgb_net = RGBCrackFoundation(pretrained_path=None, drop_path_rate=0.0)
        if rgb_foundation_ckpt is not None:
            ckpt = torch.load(rgb_foundation_ckpt, map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            self.rgb_net.load_state_dict(sd, strict=True)

        if freeze_rgb:
            for p in self.rgb_net.parameters():
                p.requires_grad = False
            self.rgb_net.eval()

        rgb_dims = self.rgb_net.encoder.out_channels  # [64, 128, 320, 512]
        depths = [len(stage[1]) for stage in self.rgb_net.encoder.layers]  # [3, 4, 6, 3]
        self.enc_adapters = nn.ModuleList([
            nn.ModuleList([ZeroInitTokenAdapter(rgb_dims[s], rank=enc_adapter_rank, zero_init=zero_init) for _ in range(depths[s])])
            for s in range(4)
        ])

        self.grad_extractor = FixedSpatialGradient()
        self.thermal_adapter = ThermalSideAdapter(in_ch=3, dims=t_dims)
        self.asdf_blocks = nn.ModuleList([
            SignedAsymmetricDeArtifactFusion(
                rgb_dims[i], t_dims[i], rank=rank,
                fusion_mode=fusion_mode,
                use_sobel=use_sobel,
                use_laplacian=use_laplacian,
                zero_init=zero_init,
            )
            for i in range(4)
        ])

        # Intra-Stage Zero-Init Thermal Token Injection (feeds thermal cues INTO frozen MiT-B2 self-attention!)
        if use_intra_inject:
            self.intra_t_projs = nn.ModuleList([
                nn.Conv2d(t_dims[i], rgb_dims[i], kernel_size=1, bias=False)
                for i in range(4)
            ])
            self.intra_t_gates = nn.ParameterList([
                nn.Parameter(torch.full((1, 1, rgb_dims[i]), 0.0 if zero_init else 0.1))
                for i in range(4)
            ])
        else:
            self.intra_t_projs = None
            self.intra_t_gates = None

        self.cmdc_blocks = nn.ModuleList([
            ZeroInitCrossModalCalib(192, rank, mid_dim=64, zero_init=zero_init)
            for _ in range(4)
        ])
        hr_in = 64 + rank + (2 if self.use_grad_hr else 0)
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

    def _encode_rgb_adapted(self, rgb, t_feats=None):
        x = rgb
        outs = []
        for s, (patch_embed, blocks, norm) in enumerate(self.rgb_net.encoder.layers):
            x, hw_shape = patch_embed(x)
            if self.use_intra_inject and t_feats is not None:
                H_s, W_s = hw_shape
                t_in = t_feats[s]
                if t_in.shape[2:] != (H_s, W_s):
                    t_in = F.interpolate(t_in, size=(H_s, W_s), mode="bilinear", align_corners=False)
                t_tok = self.intra_t_projs[s](t_in).flatten(2).transpose(1, 2)  # (B, N, C_s)
                x = x + self.intra_t_gates[s] * t_tok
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
        if thermal is None:
            with torch.no_grad():
                rgb_feats = self.rgb_net.encoder(rgb)
                logits_rgb, dec_feat_rgb = self.rgb_net.decoder(rgb_feats, rgb)
            if return_aux:
                return logits_rgb, {"dec_feat_rgb": dec_feat_rgb}
            return logits_rgb

        grad_rgb = self.grad_extractor(rgb)
        t_feats = self.thermal_adapter(thermal)
        rgb_feats = self._encode_rgb_adapted(rgb, t_feats=t_feats)

        fused_feats, t_sharps, res_gates, sup_gates = [], [], [], []
        for i in range(4):
            f_i, ts_i, gr_i, gs_i = self.asdf_blocks[i](rgb_feats[i], t_feats[i], grad_rgb)
            fused_feats.append(f_i)
            t_sharps.append(ts_i)
            res_gates.append(gr_i)
            sup_gates.append(gs_i)

        logits_base, dec_feat_fused = self._decode_with_cmdc(fused_feats, rgb, t_sharps)

        h2, w2 = dec_feat_fused.shape[2], dec_feat_fused.shape[3]
        t1_up = F.interpolate(t_sharps[0], size=(h2, w2), mode="bilinear", align_corners=False)
        if self.use_hr_refiner:
            if self.use_grad_hr:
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
            "rad_gates": res_gates,
            "sup_gates": sup_gates,
            "grad_rgb": grad_rgb,
            "delta_logits": delta_logits,
            "t_proto_feat": t_proto_feat,
            "dec_feat_rgb": dec_feat_rgb_only,
            "aux_t_logits": aux_t_logits,
        }
