"""Independent recurrence checks; detects wrong SSI axes, dt order and chunk boundaries."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from lib.model.sama_ssm import SAMAMixer, temporal_ssd
from lib.model.sama_loss import weighted_mpjpe


def main():
    torch.manual_seed(4)
    torch.set_num_threads(2)
    # Temporal reference is a direct recurrence, independent of chunked SSD algebra.
    x = torch.randn(2, 13, 2, 3, dtype=torch.double, requires_grad=True)
    a = -torch.rand(2, 13, 2, dtype=torch.double)
    b = torch.randn(2, 13, 1, 5, dtype=torch.double)
    c = torch.randn_like(b)
    h = torch.zeros(2, 2, 3, 5, dtype=torch.double)
    ys = []
    for t in range(13):
        h = a[:,t].exp()[...,None,None] * h + x[:,t,...,None] * b[:,t,:,None,:]
        ys.append((h * c[:,t,:,None,:]).sum(-1))
    expected = torch.stack(ys, 1)
    for chunk in (1, 4, 13, 64):
        actual = temporal_ssd(x, a, b, c, chunk)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
        g = torch.autograd.grad(actual.square().sum(), x, retain_graph=True)[0]
        g_ref = torch.autograd.grad(expected.square().sum(), x, retain_graph=True)[0]
        torch.testing.assert_close(g, g_ref, rtol=1e-8, atol=1e-8)
    # SSI reference: explicitly materialize all hidden states, then apply Eq.6.
    mixer = SAMAMixer(8, True, d_state=3, expand=2, headdim=4).double()
    u = torch.randn(2,17,8,dtype=torch.double)
    z, xbc, dt = mixer.in_proj(u).split([16,22,4],-1)
    dt = F.softplus(dt + mixer.dt_bias)
    xbc = F.silu(mixer.conv(xbc.transpose(1,2))[...,:17].transpose(1,2))
    sx, sb, sc = xbc.split([16,3,3],-1)
    sx = sx.reshape(2,17,4,4)
    matrix = mixer.adjacency_logits.softmax(-1)
    fused = sx + torch.einsum('ij,bjhp->bihp',matrix,sx)
    state = torch.zeros(2,4,4,3,dtype=torch.double)
    states = []
    for t in range(17):
        decay = (-mixer.A_log.exp()*dt[:,t]).exp()
        state = decay[...,None,None]*state + dt[:,t,:,None,None]*fused[:,t,...,None]*sb[:,t,None,None,:]
        states.append(state)
    states = torch.stack(states,1)
    states = states + torch.einsum('ij,bjhpn->bihpn',matrix,states)
    result = torch.einsum('bihpn,bin->bihp',states,sc) + sx*mixer.D[None,None,:,None]
    result = result.reshape(2,17,16)*F.silu(z)
    result = result*torch.rsqrt(result.square().mean(-1,keepdim=True)+1e-5)*mixer.norm_weight
    expected = mixer.out_proj(result)
    actual = mixer(u)
    torch.testing.assert_close(actual,expected,rtol=1e-9,atol=1e-9)
    for p in (mixer.adjacency_logits, mixer.dt_bias):
        g = torch.autograd.grad(actual.square().sum(),p,retain_graph=True)[0]
        gr = torch.autograd.grad(expected.square().sum(),p,retain_graph=True)[0]
        torch.testing.assert_close(g,gr,rtol=1e-8,atol=1e-8)
    pred = torch.ones(1,3,17,3)
    torch.testing.assert_close(weighted_mpjpe(pred,torch.zeros_like(pred),[1]*17),torch.tensor(3.).sqrt())
    print('PASS: temporal SSD outputs/gradients (4 chunk sizes), SSI state fusion outputs/gradients, weighted loss')


if __name__ == '__main__':
    main()
