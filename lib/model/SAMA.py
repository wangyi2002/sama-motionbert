"""Configurable SAMA reconstruction; original author sources are retained.

K/D follow the ICCV supplementary material. Unspecified settings and differences
from the supplied experimental implementation are recorded in docs/SAMA_REPRODUCTION.md.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from lib.model.sama_blocks import Block, trunc_normal_
from lib.model.sama_ssm import SAMAMixer


class SAMA(nn.Module):
    def __init__(self, dim_in=3, dim_out=3, dim_feat=256, depth=8, num_heads=8,
                 mlp_ratio=4, num_joints=17, maxlen=243, d_state=128,
                 expand=2, headdim=64, d_conv=3, chunk_size=64,
                 ssi_mode='paper', drop_path_rate=0., checkpoint_blocks=False,
                 temporal_d_state=256, temporal_headdim=128, temporal_d_conv=5):
        super().__init__()
        if num_joints != 17 or dim_feat % num_heads or depth < 1:
            raise ValueError('SAMA requires 17 joints, positive depth, and dim_feat divisible by num_heads')
        self.dim_in, self.maxlen = dim_in, maxlen
        self.checkpoint_blocks = checkpoint_blocks
        self.joints_embed = nn.Linear(dim_in, dim_feat)
        self.blocks_st = nn.ModuleList([
            Block(dim_feat, num_heads, mlp_ratio=mlp_ratio, st_mode='stage_st',
                  drop_path=float(drop_path_rate * i / max(1, depth-1))) for i in range(depth)])
        self.norm = nn.LayerNorm(dim_feat)
        # SAMA-FIX: author forward bypassed pre_logits. Project active dim_feat directly to xyz.
        self.head = nn.Linear(dim_feat, dim_out)
        self.apply(self._init_weights)
        # Initialize SSM after generic Linear init, preserving its dedicated dt/A/D setup.
        common = dict(d_state=d_state, expand=expand, headdim=headdim,
                      d_conv=d_conv, chunk_size=chunk_size, ssi_mode=ssi_mode)
        self.smamba = nn.ModuleList([SAMAMixer(dim_feat, True, **common) for _ in range(depth)])
        # Author mamba2t defaults differ from spatial mamba2; do not silently tie them.
        temporal = dict(common, d_state=temporal_d_state, headdim=temporal_headdim,
                        d_conv=temporal_d_conv)
        self.tmamba = nn.ModuleList([SAMAMixer(dim_feat, False, **temporal) for _ in range(depth)])
        # Paper Sec.3.2: no spatial or temporal position embeddings.

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _run(self, module, *args):
        # Optional activation recomputation changes memory/time, not model parameters.
        if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    def forward(self, x, return_rep=False):
        if x.ndim != 4 or x.shape[2:] != (17, self.dim_in):
            raise ValueError(f'Expected [B,T,17,{self.dim_in}], got {tuple(x.shape)}')
        batch, frames, joints, _ = x.shape
        if not 1 <= frames <= self.maxlen:
            raise ValueError(f'Expected 1 <= T <= {self.maxlen}, got {frames}')
        x = self.joints_embed(x).reshape(batch*frames, joints, -1)
        # Preserve author's stage order: K*(SSI -> MSM), then K*(spatial -> temporal attention).
        for spatial, temporal in zip(self.smamba, self.tmamba):
            x = x + self._run(spatial, x)
            x = x.reshape(batch, frames, joints, -1).permute(0,2,1,3).reshape(batch*joints, frames, -1)
            x = x + self._run(temporal, x)
            x = x.reshape(batch, joints, frames, -1).permute(0,2,1,3).reshape(batch*frames, joints, -1)
        for block in self.blocks_st:
            x = self._run(block, x, frames)
        x = self.norm(x).reshape(batch, frames, joints, -1)
        return x if return_rep else self.head(x)

    def get_representation(self, x):
        return self.forward(x, return_rep=True)
