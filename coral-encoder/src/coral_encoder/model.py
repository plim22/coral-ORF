"""Four RoPE attention blocks and metadata-free nucleotide heads."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .config import MODEL


class RotaryBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        dimension = width // heads
        self.register_buffer(
            "frequency",
            torch.exp(-math.log(10000) * torch.arange(0, dimension, 2) / dimension),
        )
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.pre = nn.LayerNorm(width)
        self.post = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, MODEL["ff_width"]),
            nn.GELU(),
            nn.Linear(MODEL["ff_width"], width),
        )

    def forward(self, x, pos, valid):
        b, t, w = x.shape
        q, k, v = (
            self.qkv(self.pre(x))
            .view(b, t, 3, self.heads, w // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        # Tile-relative positions preserve pairwise distance; absolute transcript
        # coordinates enter only the analytical frame bookkeeping.
        angle = pos[:, None, :, None].float() * self.frequency
        cos, sin = angle.cos().to(q.dtype), angle.sin().to(q.dtype)

        def rotate(z):
            a, b = z[..., ::2], z[..., 1::2]
            return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)

        a = F.scaled_dot_product_attention(
            rotate(q), rotate(k), v, attn_mask=valid[:, None, None, :]
        )
        x = x + self.out(a.transpose(1, 2).reshape(b, t, w))
        return (x + self.ff(self.post(x))).masked_fill(~valid[..., None], 0)


class Encoder(nn.Module):
    """Predict density, latent frame shares and positional shape for a masked tile."""

    def __init__(self):
        super().__init__()
        width = MODEL["width"]
        kernels = MODEL["kernels"]
        self.stem = nn.ModuleList(
            nn.Conv1d(13, width // len(kernels), k, padding=k // 2) for k in kernels
        )
        self.blocks = nn.ModuleList(
            RotaryBlock(width, MODEL["heads"]) for _ in range(MODEL["blocks"])
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 5)
        nn.init.constant_(self.head.bias[0], -5.0)

    def forward(self, b):
        valid = b["valid"]
        seq = torch.where(valid, b["seq"], 0)
        host = torch.where(valid, b["host"], 0)
        hidden = b["mask"] & valid
        visible = torch.where(valid & ~hidden, b["visible"], 0)
        features = torch.cat(
            [
                F.one_hot(seq, 5),
                F.one_hot(host, 5),
                b["mapped"][..., None],
                visible[..., None],
                hidden[..., None],
            ],
            dim=-1,
        )
        features = features.masked_fill(~valid[..., None], 0).transpose(1, 2)
        x = torch.cat([F.gelu(conv(features)) for conv in self.stem], 1).transpose(1, 2)
        pos = torch.arange(x.shape[1], device=x.device)[None]
        for block in self.blocks:
            x = block(x, pos, valid)
        state = self.norm(x).masked_fill(~valid[..., None], 0)
        h = self.head(state).float()
        # Rotate relative phase probabilities to absolute transcript frame coordinates.
        frame = (torch.arange(3, device=x.device) - b["pos"][..., None]).remainder(3)
        alpha = h[..., 1:4].softmax(-1).gather(-1, frame)
        return dict(
            rate=F.softplus(h[..., 0]) + 1e-9, alpha=alpha, shape=h[..., 4], state=state
        )
