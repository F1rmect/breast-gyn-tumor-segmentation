"""Tumor segmentation network: distilled encoder, context module, wide-field branch, and decoder.

The network works on blocks of 5 x 5 windows. A window is 160 um wide and has 320 x 320 pixels.
"""
import math

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn


def resize(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def normalize(rgb):
    mean, std = rgb.new_tensor([[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]])[:, None, :, None, None]
    return (rgb - mean) / std


def conv(i, o, k=3, s=1, batch_norm=False):
    norm, act = (nn.BatchNorm2d(o), nn.SiLU()) if batch_norm else (nn.GroupNorm(8 if o <= 96 else 32, o), nn.GELU())
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2 if k % 2 else 0, bias=False), norm, act)


class Block(nn.Module):
    """Transformer layer."""

    def __init__(self, dim, heads, ratio=4, scale=None):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, ratio * dim), nn.GELU(), nn.Linear(ratio * dim, dim))
        self.scale = nn.Parameter(torch.full((2, dim), scale)) if scale else (1, 1)

    def forward(self, x, mask=None):
        b, n, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, mask).transpose(1, 2).reshape(b, n, c)
        x = x + self.scale[0] * self.proj(y)
        return x + self.scale[1] * self.mlp(self.norm2(x))


class CrossStage(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.split, self.join = conv(c, c, 1, batch_norm=True), conv(3 * c // 2, c, 1, batch_norm=True)
        self.body = nn.Sequential(*(conv(c // 2, c // 2, batch_norm=True) for _ in range(2)))

    def forward(self, x):
        a, b = self.split(x).chunk(2, 1)
        return self.join(torch.cat([a, b, b + self.body(b)], 1))


class Encoder(nn.Module):
    """Window (256 x 256 pixels) -> feature maps with 64, 32, 16, and 8 positions per side, and the class token."""

    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(conv(3, 48, 3, 2, True), conv(48, 96, 3, 2, True), CrossStage(96))
        self.stage2 = nn.Sequential(conv(96, 192, 3, 2, True), CrossStage(192))
        self.stage3 = conv(192, 768, 3, 2, True)
        self.position = nn.Conv2d(768, 768, 3, padding=1, groups=768)
        self.class_token = nn.Parameter(0.02 * torch.randn(1, 1, 768))
        self.blocks = nn.Sequential(*(Block(768, 12, scale=1e-4) for _ in range(13)))
        self.norm = nn.LayerNorm(768)

    def forward(self, x):
        f64 = self.stage1(x)
        f32 = self.stage2(f64)
        x = self.stage3(f32)
        tokens = (x + self.position(x)).flatten(2).transpose(1, 2)
        tokens = self.norm(self.blocks(torch.cat([self.class_token.expand(len(x), -1, -1), tokens], 1)))
        f16 = tokens[:, 1:].transpose(1, 2).reshape(x.shape)
        return f64, f32, f16, F.avg_pool2d(f16, 2), tokens[:, 0]


class Context(nn.Module):
    """Relates all 40 x 40 positions of a block to one another. Changes nothing before training."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Block(512, 8) for _ in range(4))
        self.norm, self.out = nn.LayerNorm(512), nn.Linear(512, 512)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        angle = (torch.arange(40) - 19.5)[:, None] * torch.exp(torch.arange(128) * (-math.log(10000) / 128))
        code = torch.cat([angle.sin(), angle.cos()], 1)
        code = torch.cat([code[:, None].expand(-1, 40, -1), code[None].expand(40, -1, -1)], -1)
        self.register_buffer('code', code.flatten(0, 1), persistent=False)

    def forward(self, x, here):
        tokens = x.flatten(2).transpose(1, 2)
        y = tokens + self.code.to(tokens.dtype)
        for block in self.blocks:
            y = block(y, here.flatten(2)[:, None])
        y = tokens + self.out(self.norm(y))
        return y.transpose(1, 2).reshape(x.shape) * here


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(*conv(c, c), *conv(c, c)[:2])

    def forward(self, x):
        return F.gelu(x + self.body(x))


class WideField(nn.Module):
    """Sees 7.84 x 7.84 mm (49 x 49 windows) around a block, 10 um per pixel.

    Returns the part at the position of the block and a map of the whole field."""

    def __init__(self):
        super().__init__()
        self.s4 = nn.Sequential(conv(3, 48, 4, 4), Residual(48))
        self.s8 = nn.Sequential(conv(48, 96, 2, 2), Residual(96))
        self.s16 = nn.Sequential(conv(96, 192, 2, 2), Residual(192))
        self.s32 = nn.Sequential(conv(192, 384, 2, 2), Residual(384))
        self.blocks = nn.ModuleList(Block(384, 6, ratio=5, scale=0.08) for _ in range(4))
        self.norm = nn.LayerNorm(384)
        self.l32, self.l16, self.l8, self.l4 = conv(384, 96, 1), conv(192, 96, 1), conv(96, 64, 1), conv(48, 64, 1)
        self.p16, self.p8, self.p4 = conv(96, 96), conv(96, 96), conv(64, 64)
        self.out = nn.Sequential(nn.Conv2d(64, 512, 1, bias=False), nn.GroupNorm(32, 512))
        axis = torch.arange(25) * 49 / 25                       # attention falls with the distance (in windows)
        grid = torch.cartesian_prod(axis, axis)
        distance = (grid[:, None] - grid).norm(dim=-1)
        slope = 0.65 / 2 ** torch.arange(6)[:, None, None]
        self.register_buffer('bias', -slope * distance, persistent=False)

    def forward(self, x, present):
        a = self.s4(normalize(x))
        b = self.s8(a)
        c = self.s16(b)
        d = self.s32(resize(c, 50))
        keep = F.max_pool2d(present[:, None].float(), 3, 2, 1).bool().flatten(2)[:, None]
        mask = self.bias.to(d.dtype).masked_fill(~keep, -1e4)
        tokens = d.flatten(2).transpose(1, 2)
        for block in self.blocks:
            tokens = block(tokens, mask)
        d = self.norm(tokens).transpose(1, 2).reshape(d.shape).to(d.dtype)
        c = self.p16(self.l16(c) + resize(self.l32(d), 49))
        b = self.p8(b + resize(c, 98))
        a, near = a[:, :, 86:110, 86:110], b[:, :, 43:55, 43:55]                    # the block and a margin
        a = self.p4(self.l4(a) + resize(self.l8(near), 24))[:, :, 2:-2, 2:-2]
        return self.out(resize(a, 40)), b


class Gate(nn.Module):
    """Gated fusion of the context module (x) with the wide-field branch (v)."""

    def __init__(self):
        super().__init__()
        self.gate, self.film = nn.Conv2d(512, 512, 1), nn.Conv2d(512, 1024, 1)
        nn.init.constant_(self.gate.bias, -1.5)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, v, here):
        film = self.film(v).tanh()
        if self.training:                                       # some blocks without the wide field or without film
            here = here & (torch.rand(len(x), 1, 1, 1, device=x.device) >= 0.15)
            film = film * (torch.rand(len(x), 1, 1, 1, device=x.device) >= 0.3)
        scale, shift = film.chunk(2, 1)
        x = x + self.gate(x).sigmoid() * v * here
        return x + 0.5 * (x * scale + shift) * here


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.steps = nn.ModuleList(nn.Sequential(conv(i, o), conv(o, o))
                                   for i, o in ((768, 256), (384, 128), (192, 128)))
        self.head = nn.Conv2d(128, 1, 1)
        nn.init.constant_(self.head.bias, -2)

    def forward(self, x, skips):
        maps = []
        for step, skip in zip(self.steps, skips):
            x = step(torch.cat([resize(x, skip.shape[-1]), skip], 1))
            maps.append(x)
        return maps


class TumorSegmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.neck = nn.ModuleList(nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.GroupNorm(16 if o == 64 else 32, o))
                                  for i, o in ((96, 64), (192, 128), (768, 256), (768, 512)))
        self.context, self.wide, self.gate, self.decoder = Context(), WideField(), Gate(), Decoder()

    def encode(self, windows):
        """Windows (N, 3, 320, 320), RGB from 0 to 1 -> four feature maps (N, C, s, s) with s = 64, 32, 16, and 8."""
        return [neck(x) for neck, x in zip(self.neck, self.encoder(normalize(resize(windows, 256))))]

    def decode(self, maps, field, present, details=False):
        """Tumor logits (B, 1, 320, 320) of B blocks.

        maps:    the feature maps of the 25 windows of each block, joined to (B, C, 5s, 5s)
        field:   49 x 49 windows around each block, 16 pixels per window (B, 3, 784, 784), RGB from 0 to 1
        present: the windows of the field that contain tissue (B, 49, 49)
        details: also return the three maps of the decoder and the map of the whole field (for training)
        """
        here = present[:, None, 22:27, 22:27].repeat_interleave(8, 2).repeat_interleave(8, 3)
        near, whole = self.wide(field, present)
        steps = self.decoder(self.gate(self.context(maps[3], here), near, here), maps[2::-1])
        tumor = self.decoder.head(steps[-1])
        return (tumor, steps, whole) if details else tumor


def load_model(weights, device='cuda'):
    model = TumorSegmenter()
    model.load_state_dict(load_file(weights))
    return model.eval().requires_grad_(False).to(device, memory_format=torch.channels_last)
