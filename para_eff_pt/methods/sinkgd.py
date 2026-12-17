from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

from para_eff_pt.core.base_method import BaseMethod, register_method


def _paper_adam_param_ids(model: nn.Module) -> set[int]:
    ids: set[int] = set()
    for module_name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            for p in module.parameters(recurse=False):
                if p.requires_grad:
                    ids.add(id(p))
            continue
        cls_name = module.__class__.__name__
        if "RMSNorm" in cls_name:
            for p in module.parameters(recurse=False):
                if p.requires_grad:
                    ids.add(id(p))
            continue
        if isinstance(module, nn.Linear) and (
            module_name == "lm_head" or module_name.endswith(".lm_head")
        ):
            for p in module.parameters(recurse=False):
                if p.requires_grad:
                    ids.add(id(p))
    return ids


def _sinkhorn_normalize_matrix(
    g: torch.Tensor, num_iters: int, eps: float
) -> torch.Tensor:
    m, n = g.shape
    sqrt_m = math.sqrt(float(m))
    sqrt_n = math.sqrt(float(n))
    x = g.clone()
    for _ in range(num_iters):
        row_norm = torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp_min(eps)
        x = x * (sqrt_n / row_norm)
        col_norm = torch.linalg.vector_norm(x, dim=0, keepdim=True).clamp_min(eps)
        x = x * (sqrt_m / col_norm)
    return x


def _normalize_grad(g: torch.Tensor, num_iters: int, eps: float) -> torch.Tensor:
    if g.dim() == 2:
        return _sinkhorn_normalize_matrix(g, num_iters, eps)
    fn = g.norm().clamp_min(eps)
    return g / fn


class SinkGDOptimizer(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        sinkhorn_iters: int = 10,
        eps: float = 1e-8,
    ):
        defaults = dict(lr=lr, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.eps = float(eps)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError(
                        "SinkGDOptimizer does not support sparse gradients."
                    )
                ng = _normalize_grad(g, self.sinkhorn_iters, self.eps)
                p.add_(ng, alpha=-lr)
                if wd > 0:
                    p.add_(p, alpha=-lr * wd)
        return loss


class _SinkGDAdamWCombo(Optimizer):
    def __init__(
        self,
        adamw_opt: torch.optim.AdamW,
        sink_opt: SinkGDOptimizer,
    ) -> None:
        self.adamw = adamw_opt
        self.sink = sink_opt
        params: list[nn.Parameter] = []
        all_groups: list[dict[str, Any]] = []
        for g in self.adamw.param_groups:
            params.extend(g["params"])
            all_groups.append(g)
        for g in self.sink.param_groups:
            params.extend(g["params"])
            all_groups.append(g)
        defaults = {
            "lr": all_groups[0]["lr"],
            "weight_decay": all_groups[0].get("weight_decay", 0.0),
        }
        super().__init__(params, defaults)
        self.param_groups = all_groups

    def zero_grad(self, set_to_none: bool = False) -> None:
        self.adamw.zero_grad(set_to_none=set_to_none)
        self.sink.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        n_adam = len(self.adamw.param_groups)
        for i, g in enumerate(self.adamw.param_groups):
            g["lr"] = self.param_groups[i]["lr"]
            g["weight_decay"] = self.param_groups[i].get(
                "weight_decay", g.get("weight_decay", 0.0)
            )
        for j, g in enumerate(self.sink.param_groups):
            g["lr"] = self.param_groups[j + n_adam]["lr"]
            g["weight_decay"] = self.param_groups[j + n_adam].get(
                "weight_decay", g.get("weight_decay", 0.0)
            )

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.adamw.step(closure=None)
        self.sink.step(closure=None)
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "adamw": self.adamw.state_dict(),
            "sinkgd": self.sink.state_dict(),
            "param_groups": self.param_groups,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.adamw.load_state_dict(state_dict["adamw"])
        self.sink.load_state_dict(state_dict["sinkgd"])
        self.param_groups = state_dict["param_groups"]


@register_method("sinkgd")
class SinkGDMethod(BaseMethod):
    def build_param_groups(self, model: nn.Module, args: Any) -> list[dict[str, Any]]:
        adam_ids = _paper_adam_param_ids(model)
        trainable = [p for p in model.parameters() if p.requires_grad]
        adam_params = [p for p in trainable if id(p) in adam_ids]
        sink_params = [p for p in trainable if id(p) not in adam_ids]
        return [{"params": adam_params}, {"params": sink_params}]

    def build_optimizer(self, param_groups, args):
        adam_params = param_groups[0]["params"]
        sink_params = param_groups[1]["params"]

        adam_beta1 = args.beta1
        beta2 = getattr(args, "beta2", 0.999)
        sink_lr_scale = float(getattr(args, "sinkgd_sink_lr_scale", 1.0))
        if sink_lr_scale <= 0.0:
            raise ValueError("--sinkgd_sink_lr_scale must be positive.")

        sink_base_lr = float(args.lr) * sink_lr_scale

        if not sink_params:
            return torch.optim.AdamW(
                adam_params,
                lr=args.lr,
                weight_decay=args.weight_decay,
                betas=(adam_beta1, beta2),
                eps=args.eps,
            )
        if not adam_params:
            return SinkGDOptimizer(
                [{"params": sink_params}],
                lr=sink_base_lr,
                weight_decay=args.weight_decay,
                sinkhorn_iters=args.sinkhorn_iters,
                eps=args.sinkgd_eps,
            )

        adamw = torch.optim.AdamW(
            adam_params,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(adam_beta1, beta2),
            eps=args.eps,
        )
        sink = SinkGDOptimizer(
            [{"params": sink_params}],
            lr=sink_base_lr,
            weight_decay=args.weight_decay,
            sinkhorn_iters=args.sinkhorn_iters,
            eps=args.sinkgd_eps,
        )
        return _SinkGDAdamWCombo(adamw, sink)
