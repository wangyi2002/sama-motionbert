"""SAMA pose-only SSI/MSM, adapted from the author-supplied mamba2*.py.

SAMA-FIX comments distinguish runnable engineering choices from published facts.
Original author files remain unchanged for comparison. No CUDA extension required.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange, repeat


def segsum(x):
    # SAMA-FIX: allocate on the input device, never on implicit cuda:0.
    length = x.shape[-1]
    y = repeat(x, '... l -> ... l s', s=length)
    lower = torch.ones(length, length, dtype=torch.bool, device=x.device).tril(-1)
    y = y.masked_fill(~lower, 0).cumsum(-2)
    causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
    return y.masked_fill(~causal, -torch.inf)


def temporal_ssd(x, a, b, c, chunk_size):
    """Minimal SSD; right zero padding preserves all valid causal outputs.

Based on state-spaces/mamba/mamba_ssm/modules/ssd_minimal.py.
Chunking changes evaluation order, not the modeled time direction.
"""
    length = x.shape[1]
    pad = (-length) % chunk_size
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        a = F.pad(a, (0, 0, 0, pad))
        b = F.pad(b, (0, 0, 0, 0, 0, pad))
        c = F.pad(c, (0, 0, 0, 0, 0, pad))
    x, a, b, c = [rearrange(t, 'b (c l) ... -> b c l ...', l=chunk_size) for t in (x, a, b, c)]
    a = rearrange(a, 'b c l h -> b h c l')
    cumulative = a.cumsum(-1)
    decay = segsum(a).exp()
    # Explicit contraction order avoids materializing [B,T,T,H,P,N].
    cb = torch.einsum('bclhn,bcshn->bchls', c, b)
    diagonal = torch.einsum('bchls,bcshp->bclhp', cb * decay.permute(0, 2, 1, 3, 4), x)
    decay_states = (cumulative[..., -1:] - cumulative).exp()
    states = torch.einsum('bclhn,bhcl,bclhp->bchpn', b, decay_states, x)
    states = torch.cat((torch.zeros_like(states[:, :1]), states), 1)
    decay_chunk = segsum(F.pad(cumulative[..., -1], (1, 0))).exp()
    states = torch.einsum('bhzc,bchpn->bzhpn', decay_chunk, states)[:, :-1]
    off_diagonal = torch.einsum('bclhn,bchpn,bhcl->bclhp', c, states, cumulative.exp())
    return rearrange(diagonal + off_diagonal, 'b c l h p -> b (c l) h p')[:, :length]


class SAMAMixer(nn.Module):
    def __init__(self, dim, spatial, d_state=128, expand=2, headdim=64,
                 d_conv=3, chunk_size=64, ssi_mode='paper'):
        super().__init__()
        inner = dim * expand
        if inner % headdim or min(dim, d_state, expand, headdim, d_conv, chunk_size) <= 0:
            raise ValueError('Positive SSM dimensions and expand*dim divisible by headdim required')
        if ssi_mode not in ('paper', 'author_feature'):
            raise ValueError('ssi_mode must be paper or author_feature')
        self.inner, self.heads, self.headdim = inner, inner // headdim, headdim
        self.d_state, self.spatial = d_state, spatial
        self.chunk_size, self.ssi_mode = chunk_size, ssi_mode
        conv_dim = inner + 2 * d_state
        # SAMA-FIX: MSM generates dt only through motion convolution; remove unused dt0 rows.
        self.in_proj = nn.Linear(dim, inner + conv_dim + (self.heads if spatial else 0), bias=False)
        self.conv = nn.Conv1d(conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv-1)
        self.dt_bias = nn.Parameter(torch.empty(self.heads))
        self.A_log = nn.Parameter(torch.empty(self.heads))
        self.D = nn.Parameter(torch.ones(self.heads))
        self.norm_weight = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, dim, bias=False)
        # SAMA-FIX: valid Mamba2-style initialization; torch.empty alone is uninitialized.
        with torch.no_grad():
            dt = torch.exp(torch.empty(self.heads).uniform_(math.log(.001), math.log(.1)))
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            self.A_log.copy_(torch.empty(self.heads).uniform_(1, 16).log())
        if spatial:
            edges = [(0,1),(1,2),(2,3),(0,4),(4,5),(5,6),(0,7),(7,8),
                     (8,9),(9,10),(8,11),(11,12),(12,13),(8,14),(14,15),(15,16)]
            adjacency = torch.eye(17)
            for i, j in edges:
                adjacency[i,j] = adjacency[j,i] = 1
            degree = adjacency.sum(-1).rsqrt()
            # Eq.4: learn logits initialized with degree-normalized physical adjacency.
            logits = degree[:, None] * adjacency * degree[None, :]
            self.adjacency_logits = nn.Parameter(logits if ssi_mode == 'paper' else torch.zeros_like(logits))
        else:
            # Eq.7: dt_t depends on [u_(t-1),u_t]. Left padding, not padding='same'.
            self.motion_dt = nn.Conv1d(dim, self.heads, kernel_size=2)

    def forward(self, u):
        length = u.shape[1]
        projected = self.in_proj(u)
        if self.spatial:
            if length != 17:
                raise ValueError('SSI requires the H36M 17-joint order')
            z, xbc, dt = projected.split([self.inner, self.inner+2*self.d_state, self.heads], -1)
        else:
            z, xbc = projected.split([self.inner, self.inner+2*self.d_state], -1)
            dt = self.motion_dt(F.pad(u.transpose(1,2), (1,0))).transpose(1,2)
        dt = F.softplus(dt + self.dt_bias)
        xbc = F.silu(self.conv(xbc.transpose(1,2))[..., :length].transpose(1,2))
        x, b, c = xbc.split([self.inner, self.d_state, self.d_state], -1)
        x = rearrange(x, 'b l (h p) -> b l h p', p=self.headdim)
        a = -self.A_log.exp() * dt
        if self.spatial:
            matrix = self.adjacency_logits.softmax(-1)
            if self.ssi_mode == 'paper':
                # Eqs.5-6: mix features BEFORE per-token dt, and mix hidden states BEFORE C.
                fused = x + torch.einsum('ij,bjhp->bihp', matrix, x)
                decay = segsum(a.transpose(1,2)).exp()
                state_decay = decay + torch.einsum('ik,bhks->bhis', matrix, decay)
                cb = torch.einsum('bin,bsn->bis', c, b)
                y = torch.einsum('bhis,bshp->bihp', state_decay * cb[:, None], fused * dt[..., None])
            else:
                # Correct joint-axis interpretation of author's feature-only SSI experiment.
                # It does NOT implement paper Eq.6; use only as an explicitly named ablation.
                xdt = x * dt[..., None]
                fused = xdt + torch.einsum('ij,bjhp->bihp', matrix, xdt)
                decay = segsum(a.transpose(1,2)).exp()
                cb = torch.einsum('bin,bsn->bis', c, b)
                y = torch.einsum('bhis,bshp->bihp', decay * cb[:, None], fused)
        else:
            y = temporal_ssd(x * dt[..., None], a, b[:, :, None], c[:, :, None], self.chunk_size)
        y = y + x * self.D[None, None, :, None]
        y = rearrange(y, 'b l h p -> b l (h p)') * F.silu(z)
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5) * self.norm_weight
        return self.out_proj(y)
