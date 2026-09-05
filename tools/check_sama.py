"""Run before training: shape, finite gradients, active parameter count and one update."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from lib.utils.tools import get_config
from lib.utils.learning import load_backbone
from lib.model.sama_loss import sama_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/pose3d/SAMA-large-h36m.yaml')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--forward-only', action='store_true')
    parser.add_argument('--sample', help='Optional trusted preprocessed H36M clip .pkl')
    opts = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(opts.threads)
    args = get_config(opts.config)
    model = load_backbone(args).to(opts.device)
    if opts.sample:
        from lib.utils.tools import read_pkl
        sample = read_pkl(opts.sample)
        x = torch.as_tensor(sample['data_input'], dtype=torch.float32)[None].to(opts.device)
        target = torch.as_tensor(sample['data_label'], dtype=torch.float32)[None].to(opts.device)
    else:
        x = torch.randn(opts.batch_size, args.clip_len, 17, 3, device=opts.device)
        x[..., 2] = torch.rand_like(x[..., 2])
        target = torch.randn(opts.batch_size, args.clip_len, 17, 3, device=opts.device)
    if args.no_conf:
        x = x[..., :2]
    if args.rootrel:
        target = target - target[..., :1, :]
    model.train(not opts.forward_only)
    with torch.set_grad_enabled(not opts.forward_only):
        y = model(x)
        assert y.shape == target.shape and torch.isfinite(y).all()
        loss = sama_loss(y, target, args.joint_weights, args.lambda_3d_velocity, args.lambda_scale)
        assert torch.isfinite(loss)
    if not opts.forward_only:
        loss.backward()
        missing = [n for n,p in model.named_parameters() if p.grad is None]
        assert not missing, f'Inactive parameters: {missing}'
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        optimizer.step()
        assert all(torch.isfinite(p).all() for p in model.parameters())
    print(json.dumps(dict(config=opts.config, device=opts.device, shape=list(y.shape),
                         parameters=sum(p.numel() for p in model.parameters()),
                         loss=float(loss.detach()), backward=not opts.forward_only,
                         data='real clip' if opts.sample else 'synthetic',
                         status='PASS'), indent=2))


if __name__ == '__main__':
    main()
