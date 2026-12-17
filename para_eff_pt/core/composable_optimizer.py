from __future__ import annotations

from typing import Any, Callable, Optional

import torch
from torch.optim import Optimizer

from para_eff_pt.core.gradient_handler import GradientHandler
from para_eff_pt.core.momentum_kernel import MomentumKernel


class ComposableOptimizer(Optimizer):
    def __init__(
        self,
        params,
        *,
        kernel: MomentumKernel,
        handler: Optional[GradientHandler] = None,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        **defaults: Any,
    ):
        self.kernel = kernel
        self.handler = handler
        defaults.update({"lr": lr, "weight_decay": weight_decay})
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError(
                        "ComposableOptimizer does not support sparse gradients."
                    )

                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0

                has_rank = "rank" in group
                use_handler = self.handler is not None and has_rank

                if use_handler:
                    projected = self.handler.project(grad, state, group)
                    update = self.kernel.step(projected, state, group)
                    self.handler.apply_update(p, update, grad, state, group)
                else:
                    update = self.kernel.step(grad, state, group)
                    step_size = state.get("step_size", group["lr"])
                    p.add_(update, alpha=-step_size)

                if group.get("weight_decay", 0) > 0:
                    p.add_(p, alpha=-group["lr"] * group["weight_decay"])

        return loss
