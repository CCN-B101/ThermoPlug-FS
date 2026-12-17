import torch
import torch.nn as nn
import torch.nn.functional as F
from models.mit_b2 import MixVisionTransformerB2


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ProgressiveCrackDecoder(nn.Module):
    """
    Top-down multi-scale FPN decoder + shallow high-resolution detail refinement
    designed specifically to preserve 1-3 px hairline cracks while providing clean
    multi-scale feature hooks for Stage-2 Thermal Adapter fusion.
    """
    def __init__(self, in_channels=(64, 128, 320, 512), fpn_dim=192):
        super().__init__()
        c1, c2, c3, c4 = in_channels
        self.lat4 = ConvBNReLU(c4, fpn_dim, k=1, p=0)
        self.lat3 = ConvBNReLU(c3, fpn_dim, k=1, p=0)
        self.lat2 = ConvBNReLU(c2, fpn_dim, k=1, p=0)
        self.lat1 = ConvBNReLU(c1, fpn_dim, k=1, p=0)

        self.smooth3 = ConvBNReLU(fpn_dim, fpn_dim, k=3, p=1)
        self.smooth2 = ConvBNReLU(fpn_dim, fpn_dim, k=3, p=1)
        self.smooth1 = ConvBNReLU(fpn_dim, fpn_dim, k=3, p=1)

        # Lightweight shallow RGB stem at 1/2 resolution for crisp crack boundaries
        self.detail_stem = nn.Sequential(
            ConvBNReLU(3, 32, k=3, s=2, p=1),
            ConvBNReLU(32, 48, k=3, s=1, p=1),
        )

        self.fuse_all = nn.Sequential(
            ConvBNReLU(fpn_dim * 4, fpn_dim, k=3, p=1),
            nn.Dropout2d(0.1),
        )
        self.refine_half = nn.Sequential(
            ConvBNReLU(fpn_dim + 48, 96, k=3, p=1),
            ConvBNReLU(96, 64, k=3, p=1),
        )
        self.head = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, feats, rgb_img):
        f1, f2, f3, f4 = feats
        H, W = rgb_img.shape[2], rgb_img.shape[3]

        p4 = self.lat4(f4)
        p3 = self.smooth3(self.lat3(f3) + F.interpolate(p4, size=f3.shape[2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(f2) + F.interpolate(p3, size=f2.shape[2:], mode="bilinear", align_corners=False))
        p1 = self.smooth1(self.lat1(f1) + F.interpolate(p2, size=f1.shape[2:], mode="bilinear", align_corners=False))

        h1, w1 = f1.shape[2], f1.shape[3]
        multi = torch.cat([
            p1,
            F.interpolate(p2, size=(h1, w1), mode="bilinear", align_corners=False),
            F.interpolate(p3, size=(h1, w1), mode="bilinear", align_corners=False),
            F.interpolate(p4, size=(h1, w1), mode="bilinear", align_corners=False),
        ], dim=1)
        fused_q4 = self.fuse_all(multi)

        detail_h2 = self.detail_stem(rgb_img)  # 1/2 resolution
        up_h2 = F.interpolate(fused_q4, size=detail_h2.shape[2:], mode="bilinear", align_corners=False)
        refined_h2 = self.refine_half(torch.cat([up_h2, detail_h2], dim=1))
        logits = F.interpolate(self.head(refined_h2), size=(H, W), mode="bilinear", align_corners=False)
        return logits, refined_h2


class RGBCrackFoundation(nn.Module):
    def __init__(self, pretrained_path=None, drop_path_rate=0.1):
        super().__init__()
        self.encoder = MixVisionTransformerB2(in_channels=3, drop_path_rate=drop_path_rate)
        if pretrained_path is not None:
            self.encoder.load_imagenet_pretrained(pretrained_path)
        self.decoder = ProgressiveCrackDecoder(in_channels=self.encoder.out_channels, fpn_dim=192)

    def forward(self, rgb, return_feats=False):
        feats = self.encoder(rgb)
        logits, dec_feat = self.decoder(feats, rgb)
        if return_feats:
            return logits, feats, dec_feat
        return logits
