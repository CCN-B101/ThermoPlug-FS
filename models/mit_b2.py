import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_channels, embed_dims, kernel_size, stride, padding):
        super().__init__()
        self.projection = nn.Conv2d(
            in_channels, embed_dims, kernel_size=kernel_size, stride=stride, padding=padding
        )
        self.norm = nn.LayerNorm(embed_dims)

    def forward(self, x):
        x = self.projection(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, N, C)
        x = self.norm(x)
        return x, (H, W)


class EfficientMultiheadAttention(nn.Module):
    def __init__(self, embed_dims, num_heads, sr_ratio=1, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.sr_ratio = sr_ratio
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=attn_drop, batch_first=False)
        self.proj_drop = nn.Dropout(proj_drop)
        if sr_ratio > 1:
            self.sr = nn.Conv2d(embed_dims, embed_dims, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(embed_dims)

    def forward(self, x, hw_shape):
        B, N, C = x.shape
        H, W = hw_shape
        q = x.transpose(0, 1)  # (N, B, C)
        if self.sr_ratio > 1:
            x_2d = x.permute(0, 2, 1).reshape(B, C, H, W)
            kv = self.sr(x_2d).reshape(B, C, -1).permute(0, 2, 1)  # (B, N', C)
            kv = self.norm(kv).transpose(0, 1)  # (N', B, C)
        else:
            kv = q
        out, _ = self.attn(q, kv, kv, need_weights=False)
        out = self.proj_drop(out.transpose(0, 1))
        return out


class MixFFN(nn.Module):
    def __init__(self, embed_dims, feedforward_channels, drop=0.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(embed_dims, feedforward_channels, kernel_size=1),
            nn.Conv2d(
                feedforward_channels,
                feedforward_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=feedforward_channels,
            ),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv2d(feedforward_channels, embed_dims, kernel_size=1),
            nn.Dropout(drop),
        )

    def forward(self, x, hw_shape):
        B, N, C = x.shape
        H, W = hw_shape
        x_2d = x.transpose(1, 2).reshape(B, C, H, W)
        x_2d = self.layers(x_2d)
        return x_2d.flatten(2).transpose(1, 2)


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class TransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dims, num_heads, sr_ratio, ffn_ratio=4, drop=0.0, attn_drop=0.0, drop_path_rate=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dims)
        self.attn = EfficientMultiheadAttention(embed_dims, num_heads, sr_ratio=sr_ratio, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.ffn = MixFFN(embed_dims, embed_dims * ffn_ratio, drop=drop)
        self.drop_path_rate = drop_path_rate

    def forward(self, x, hw_shape):
        x = x + drop_path(self.attn(self.norm1(x), hw_shape), self.drop_path_rate, self.training)
        x = x + drop_path(self.ffn(self.norm2(x), hw_shape), self.drop_path_rate, self.training)
        return x


class MixVisionTransformerB2(nn.Module):
    """
    Clean hierarchical MiT-B2 encoder returning 4 multi-scale feature maps:
      C1=64 (1/4), C2=128 (1/8), C3=320 (1/16), C4=512 (1/32).
    Supports optional Stage-2 external residual injection without mutating RGB weights.
    """
    def __init__(self, in_channels=3, drop_path_rate=0.1):
        super().__init__()
        embed_dims = [64, 128, 320, 512]
        num_layers = [3, 4, 6, 3]
        num_heads = [1, 2, 5, 8]
        patch_sizes = [7, 3, 3, 3]
        strides = [4, 2, 2, 2]
        sr_ratios = [8, 4, 2, 1]

        self.out_channels = embed_dims
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(num_layers))]

        self.layers = nn.ModuleList()
        cur = 0
        in_ch = in_channels
        for i in range(4):
            patch_embed = OverlapPatchEmbed(
                in_channels=in_ch,
                embed_dims=embed_dims[i],
                kernel_size=patch_sizes[i],
                stride=strides[i],
                padding=patch_sizes[i] // 2,
            )
            blocks = nn.ModuleList([
                TransformerEncoderLayer(
                    embed_dims=embed_dims[i],
                    num_heads=num_heads[i],
                    sr_ratio=sr_ratios[i],
                    drop_path_rate=dpr[cur + j],
                )
                for j in range(num_layers[i])
            ])
            norm = nn.LayerNorm(embed_dims[i])
            self.layers.append(nn.ModuleList([patch_embed, blocks, norm]))
            cur += num_layers[i]
            in_ch = embed_dims[i]

    def load_imagenet_pretrained(self, ckpt_path: str):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        missing, unexpected = self.load_state_dict(sd, strict=True)
        return missing, unexpected

    def forward(self, x):
        outs = []
        for patch_embed, blocks, norm in self.layers:
            x, hw_shape = patch_embed(x)
            for blk in blocks:
                x = blk(x, hw_shape)
            x = norm(x)
            B, N, C = x.shape
            H, W = hw_shape
            x = x.transpose(1, 2).reshape(B, C, H, W).contiguous()
            outs.append(x)
        return outs
