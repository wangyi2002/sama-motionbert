"""Executed forward MACs, including SSD einsum lowered to mm/bmm.

Counts dense matmul MACs plus executed Conv1d/2d MACs. Excludes bias adds,
normalization, softmax, nonlinearities and elementwise operations.
Not a full FLOP counter; never divide by batch or frames without labeling.
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.profiler import profile, ProfilerActivity
from lib.utils.tools import get_config
from lib.utils.learning import load_backbone


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/pose3d/SAMA-author-h36m.yaml')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--train-batch', type=int, default=8)
    opts = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    cfg = get_config(opts.config)
    model = load_backbone(cfg).to(opts.device).eval()
    x = torch.randn(1, 243, 17, 3, device=opts.device)
    conv_macs = []
    def count_conv(module, inputs, output):
        kernel = 1
        for k in module.kernel_size:
            kernel *= k
        conv_macs.append(output.numel() * (module.in_channels // module.groups) * kernel)
    handles = [m.register_forward_hook(count_conv) for m in model.modules()
               if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d))]
    # CPU operator events contain the shape-based counts also for CUDA dispatch.
    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU],
                                 with_flops=True, record_shapes=True) as prof:
        model(x)
    for h in handles:
        h.remove()
    matrix = {e.key: e.flops // 2 for e in prof.key_averages()
              if e.key in ('aten::mm', 'aten::bmm', 'aten::addmm')}
    macs = sum(matrix.values()) + sum(conv_macs)
    del prof
    result = dict(parameters=sum(p.numel() for p in model.parameters()),
                  matrix_macs=matrix, convolution_macs=sum(conv_macs),
                  forward_macs_per_clip=macs, forward_macs_per_frame=macs/243,
                  paper_base_macs_per_clip=11.7e9,
                  note='Executed dense MACs; excludes elementwise ops and backward recomputation')
    # A complete optimizer step with all batch outputs in the same loss graph.
    from lib.model.loss import loss_mpjpe, n_mpjpe, loss_velocity
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                 weight_decay=cfg.weight_decay)
    x = torch.randn(opts.train_batch, 243, 17, 3, device=opts.device)
    target = torch.randn_like(x)
    if x.is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(x.device)
    output = model(x)
    loss = (loss_mpjpe(output, target) + cfg.lambda_scale*n_mpjpe(output, target)
            + cfg.lambda_3d_velocity*loss_velocity(output, target))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    result.update(train_batch=opts.train_batch, optimizer_step='PASS',
                  runtime_microbatch=model.runtime_microbatch,
                  runtime_checkpoint=model.runtime_checkpoint)
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
        result.update(peak_allocated_GiB=torch.cuda.max_memory_allocated(x.device)/2**30,
                      peak_reserved_GiB=torch.cuda.max_memory_reserved(x.device)/2**30)
    else:
        result['GPU_memory'] = 'unverified: CPU only'
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
