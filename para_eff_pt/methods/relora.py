import math

import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as F

from para_eff_pt.core.base_method import BaseMethod, register_method
from para_eff_pt.core.composable_optimizer import ComposableOptimizer


class ReLoRaLinear(nn.Module):
    def __init__(self, linear, args):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.scaling = args.lora_alpha / args.rank
        self.dropout = nn.Dropout(args.lora_dropout)
        kw = dict(device=self.weight.device, dtype=self.weight.dtype, bias=False)
        self.lora_A = nn.Linear(linear.in_features, args.rank, **kw)
        self.lora_B = nn.Linear(args.rank, linear.out_features, **kw)
        self.reset_adapter()
        self.set_full_rank_mode(args.relora_full_rank_steps > 0)

    @torch.no_grad()
    def reset_adapter(self):
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def set_full_rank_mode(self, enabled):
        self.weight.requires_grad_(enabled)
        self.lora_A.requires_grad_(not enabled)
        self.lora_B.requires_grad_(not enabled)
        self.lora_enabled = not enabled

    @torch.no_grad()
    def merge_and_reinit(self):
        self.weight.add_(self.lora_B.weight @ self.lora_A.weight, alpha=self.scaling)
        self.reset_adapter()

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        if self.lora_enabled:
            y = y + self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return y


class ReLoRaModel(nn.Module):
    def __init__(self, model, args):
        super().__init__()
        self.wrapped_model = model
        for name, layer in list(model.named_modules()):
            parent, _, leaf = name.rpartition(".")
            if isinstance(layer, nn.Linear) and leaf in args.target_modules:
                setattr(model.get_submodule(parent), leaf, ReLoRaLinear(layer, args))

    def forward(self, *args, **kwargs):
        return self.wrapped_model(*args, **kwargs)

    def projections(self):
        return (p for p in self.modules() if isinstance(p, ReLoRaLinear))


@register_method("relora")
class ReLoRAMethod(BaseMethod):
    def wrap_model(self, model, args):
        return ReLoRaModel(model, args)

    def on_step_begin(self, step, model, **ctx):
        args = ctx["args"]
        warmup = args.relora_full_rank_steps
        if step == 0 or step < warmup or (step > warmup and step % args.relora):
            return None
        for projection in model.projections():
            if step == warmup:
                projection.set_full_rank_mode(False)
                projection.reset_adapter()
            else:
                projection.merge_and_reinit()
            if dist.is_initialized():
                dist.broadcast(projection.lora_A.weight.detach(), src=0)
        model.zero_grad(set_to_none=True)
        opt = ComposableOptimizer(
            self.build_param_groups(model, args),
            kernel=self.get_momentum_kernel(args),
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
            correct_bias=True,
        )
        return {"optimizer": opt}
