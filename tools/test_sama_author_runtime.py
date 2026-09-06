"""Check scheduling changes outputs/gradients only within float32 rounding."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from lib.utils.tools import get_config
from lib.utils.learning import load_backbone
from lib.model.loss import loss_mpjpe, n_mpjpe, loss_velocity

torch.set_num_threads(4)
torch.manual_seed(13)
cfg = get_config('configs/pose3d/SAMA-author-h36m.yaml')
model = load_backbone(cfg).train()
x, target = torch.randn(2,243,17,3), torch.randn(2,243,17,3)
def run(micro, recompute):
    model.runtime_microbatch, model.runtime_checkpoint = micro, recompute
    model.zero_grad(set_to_none=True)
    y = model(x)
    loss = loss_mpjpe(y,target) + .5*n_mpjpe(y,target) + 20*loss_velocity(y,target)
    loss.backward()
    grads = {n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
    return y.detach(), grads
reference, grads = run(2, False)
actual, recomputed = run(1, True)
torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-4)
assert grads.keys() == recomputed.keys()
for name in grads:
    torch.testing.assert_close(recomputed[name], grads[name], atol=2e-4, rtol=2e-3,
                               msg=lambda msg: name + ': ' + msg)
print('PASS: full-batch loss, outputs and all active gradients agree; batch=2,T=243')
