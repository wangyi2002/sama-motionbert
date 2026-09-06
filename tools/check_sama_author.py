"""Author Base smoke test; PASS is a runtime check, not a reproduced accuracy."""
import argparse
import json
import pickle
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from lib.utils.tools import get_config
from lib.utils.learning import load_backbone
from lib.model.loss import loss_mpjpe, n_mpjpe, loss_velocity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/pose3d/SAMA-author-h36m.yaml')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--sample', help='Trusted local MotionBERT processed pickle')
    opts = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    args = get_config(opts.config)
    if args.backbone != 'SAMA_Author':
        raise ValueError('Use the SAMA_Author config for this check')
    model = load_backbone(args).to(opts.device)
    if opts.sample:
        with open(opts.sample, 'rb') as stream:
            sample = pickle.load(stream)
        x = torch.as_tensor(sample['data_input'], dtype=torch.float32).unsqueeze(0)
        target = torch.as_tensor(sample['data_label'], dtype=torch.float32).unsqueeze(0)
    else:
        x, target = torch.randn(1, 243, 17, 3), torch.randn(1, 243, 17, 3)
        x[..., 2] = 1
    x, target = x.to(opts.device), target.to(opts.device)
    if args.rootrel:
        target = target - target[:, :, 0:1, :]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    output = model(x)
    assert output.shape == target.shape == (1, 243, 17, 3)
    loss = (loss_mpjpe(output, target) + args.lambda_scale * n_mpjpe(output, target)
            + args.lambda_3d_velocity * loss_velocity(output, target))
    assert torch.isfinite(loss)
    loss.backward()
    unused = {n: p.numel() for n, p in model.named_parameters() if p.grad is None}
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    # These are dormant in the supplied author forward; do not remove them to tune counts.
    def expected_unused(name):
        return ('.sep2_t.' in name or name.startswith(('pre_logits.', 'ts_attn.', 'tokenconvmix.'))
                or (name.startswith('smamba.') and name.endswith('.adj')))
    assert all(expected_unused(n) for n in unused), unused
    before = model.head.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.head.weight)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    model.eval()
    with torch.no_grad():
        assert torch.isfinite(model(x)).all()
    total = sum(p.numel() for p in model.parameters())
    print(json.dumps(dict(status='PASS', device=opts.device, shape=list(output.shape),
                         parameters=total, parameters_without_grad=sum(unused.values()),
                         parameters_in_tensors_with_grad=total-sum(unused.values()),
                         loss=float(loss.detach()), backward=True, optimizer_step=True,
                         data='real_clip' if opts.sample else 'synthetic',
                         unused_parameters=unused), indent=2))


if __name__ == '__main__':
    main()
