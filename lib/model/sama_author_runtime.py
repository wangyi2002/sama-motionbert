"""Memory scheduling outside author sources; unchanged parameter/state_dict names."""
import torch
from torch.utils.checkpoint import checkpoint
from lib.model.sama_author.DSTformer import DSTformer


class AuthorRuntime(DSTformer):
    def __init__(self, *args, runtime_microbatch=1, runtime_checkpoint=True, **kwargs):
        super().__init__(*args, **kwargs)
        if runtime_microbatch < 1:
            raise ValueError('runtime_microbatch must be positive')
        self.runtime_microbatch = runtime_microbatch
        self.runtime_checkpoint = runtime_checkpoint

    def forward(self, x, return_rep=False):
        # MEMORY: independent clips only; NEVER split the time or joint dimensions.
        # Loss still sees the full batch, with exactly one optimizer update.
        def author_forward(part):
            return super(AuthorRuntime, self).forward(part, return_rep=return_rep)
        results = []
        for part in x.split(self.runtime_microbatch, dim=0):
            if self.training and torch.is_grad_enabled() and self.runtime_checkpoint:
                results.append(checkpoint(author_forward, part, use_reentrant=False,
                                          preserve_rng_state=True))
            else:
                results.append(author_forward(part))
        return torch.cat(results, dim=0)
