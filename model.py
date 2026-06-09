
from __future__ import annotations
from typing import Sequence, List
import torch
import torch.nn as nn
import torch.nn.functional as F

class InputEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(c_in, d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

class MultiScaleTemporalConstruction(nn.Module):
    def __init__(self, scales: Sequence[int]):
        super().__init__()
        self.scales = list(scales)
    def _temporal_pool(self, x: torch.Tensor, scale: int) -> torch.Tensor:
        if scale == 1:
            return x
        B, T, N, D = x.shape
        xr = x.permute(0,2,3,1).contiguous().view(B*N*D, 1, T)
        pooled = F.avg_pool1d(xr, kernel_size=scale, stride=scale)
        Ts = pooled.shape[-1]
        return pooled.view(B, N, D, Ts).permute(0,3,1,2).contiguous()
    def _temporal_upsample(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        B, Ts, N, D = x.shape
        xr = x.permute(0,2,3,1).contiguous().view(B*N*D, 1, Ts)
        up = F.interpolate(xr, size=target_len, mode="linear", align_corners=False)
        return up.view(B, N, D, target_len).permute(0,3,1,2).contiguous()
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        B, T, N, D = x.shape
        out = []
        for s in self.scales:
            out.append(self._temporal_upsample(self._temporal_pool(x, s), T))
        return out

class TemporalAttentionWithGate(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.gate_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, N, D = x.shape
        xs = x.permute(0,2,1,3).contiguous().view(B*N, T, D)
        attn_out, _ = self.attn(xs, xs, xs)
        gate = torch.sigmoid(self.gate_proj(xs))
        out = self.norm(xs + self.dropout(attn_out * gate))
        return out.view(B, N, T, D).permute(0,2,1,3).contiguous()

class SpatialAttentionWithGate(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.gate_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, N, D = x.shape
        xs = x.contiguous().view(B*T, N, D)
        attn_out, _ = self.attn(xs, xs, xs)
        gate = torch.sigmoid(self.gate_proj(xs))
        out = self.norm(xs + self.dropout(attn_out * gate))
        return out.view(B, T, N, D)

class FeedForwardBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.GELU()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fc2(self.dropout(self.act(self.fc1(x))))
        y = self.dropout(y)
        return self.norm(x + y)

class GSTB(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.temporal = TemporalAttentionWithGate(d_model, num_heads, dropout)
        self.spatial = SpatialAttentionWithGate(d_model, num_heads, dropout)
        self.fusion_gate = nn.Linear(2*d_model, d_model)
        self.ffn = FeedForwardBlock(d_model, d_ff, dropout)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.temporal(x)
        s = self.spatial(x)
        g = torch.sigmoid(self.fusion_gate(torch.cat([t, s], dim=-1)))
        fused = g * t + (1.0 - g) * s
        return self.ffn(fused)

class DynamicMultiScaleFusion(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.score_proj = nn.Linear(d_model, 1)
    def forward(self, feats: List[torch.Tensor]):
        scores = []
        for feat in feats:
            z = feat.mean(dim=(1,2))
            scores.append(self.score_proj(z))
        scores = torch.cat(scores, dim=1)
        weights = torch.softmax(scores, dim=1)
        fused = 0.0
        for i, feat in enumerate(feats):
            fused = fused + weights[:, i].view(-1,1,1,1) * feat
        return fused, weights

class PredictionHead(nn.Module):
    def __init__(self, d_model: int, pred_len: int, c_out: int):
        super().__init__()
        self.pred_len = pred_len
        self.c_out = c_out
        self.proj = nn.Linear(d_model, pred_len * c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, N, D)

        # 只取最后一个时间步的融合表示，而不是对整个时间维求平均
        x = x[:, -1, :, :]  # (B, N, D)

        x = self.proj(x)  # (B, N, pred_len * c_out)
        B, N, _ = x.shape

        return x.view(B, N, self.pred_len, self.c_out).permute(0, 2, 1, 3).contiguous()

class MultiScaleGSTN(nn.Module):
    def __init__(self, c_in=3, c_out=3, input_len=168, pred_len=168, d_model=32, num_heads=2, d_ff=128, dropout=0.3, scales=(1,3,6,12,24)):
        super().__init__()
        self.embedding = InputEmbedding(c_in, d_model)
        self.multi_scale = MultiScaleTemporalConstruction(scales)
        self.scale_blocks = nn.ModuleList([GSTB(d_model, num_heads, d_ff, dropout) for _ in scales])
        self.scale_fusion = DynamicMultiScaleFusion(d_model)
        self.pred_head = PredictionHead(d_model, pred_len, c_out)
    def forward(self, x: torch.Tensor):
        x = self.embedding(x)
        scale_inputs = self.multi_scale(x)
        scale_outputs = [block(feat) for feat, block in zip(scale_inputs, self.scale_blocks)]
        fused, weights = self.scale_fusion(scale_outputs)
        y_hat = self.pred_head(fused)
        return y_hat, weights
