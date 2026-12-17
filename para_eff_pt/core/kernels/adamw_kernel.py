from __future__ import annotations

import math

import torch
from torch import Tensor

from para_eff_pt.core.momentum_kernel import MomentumKernel, register_kernel


@register_kernel("adamw")
class AdamWKernel(MomentumKernel):
    def init_state(self, grad: Tensor, state: dict, group: dict) -> None:
        state["exp_avg"] = torch.zeros_like(grad)
        state["exp_avg_sq"] = torch.zeros_like(grad)

    def step(self, grad: Tensor, state: dict, group: dict) -> Tensor:
        if "exp_avg" not in state:
            self.init_state(grad, state, group)

        exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
        beta1, beta2 = group.get("betas", (0.9, 0.999))
        eps = group.get("eps", 1e-6)

        state["step"] += 1

        exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        denom = exp_avg_sq.sqrt().add_(eps)

        step_size = group["lr"]
        if group.get("correct_bias", True):
            bc1 = 1.0 - beta1 ** state["step"]
            bc2 = 1.0 - beta2 ** state["step"]
            step_size = step_size * math.sqrt(bc2) / bc1

        state["step_size"] = step_size
        return exp_avg / denom
