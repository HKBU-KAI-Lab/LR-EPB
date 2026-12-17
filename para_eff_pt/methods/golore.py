from __future__ import annotations

import math
from typing import Callable

import torch
from torch.optim import Optimizer

from para_eff_pt.core.base_method import BaseMethod, register_method
from para_eff_pt.core.param_groups import build_param_groups


class GoLoreProjector:
    def __init__(self, rank, update_proj_gap=200, scale=1.0, proj_type="std"):
        self.rank = rank
        self.update_proj_gap = update_proj_gap
        self.scale = scale
        self.ortho_matrix = None
        self.proj_type = proj_type

    def project(self, full_rank_grad, iter):
        matrix = None
        pt = self.proj_type

        def _update(type):
            nonlocal matrix
            m = self._get_ortho(full_rank_grad, type)
            matrix = m
            self.ortho_matrix = m

        if pt == "std":
            if full_rank_grad.shape[0] >= full_rank_grad.shape[1]:
                self.proj_type = "right"
                if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                    _update("right")
                low = torch.matmul(
                    full_rank_grad, self.ortho_matrix.t().to(full_rank_grad.device)
                )
            else:
                self.proj_type = "left"
                if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                    _update("left")
                low = torch.matmul(
                    self.ortho_matrix.t().to(full_rank_grad.device), full_rank_grad
                )
        elif pt == "right":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                _update("right")
            low = torch.matmul(
                full_rank_grad, self.ortho_matrix.t().to(full_rank_grad.device)
            )
        elif pt == "left":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                _update("left")
            low = torch.matmul(
                self.ortho_matrix.t().to(full_rank_grad.device), full_rank_grad
            )
        elif pt == "full":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                _update("full")
            low = torch.matmul(
                self.ortho_matrix[0].t().to(full_rank_grad.device), full_rank_grad
            ) @ self.ortho_matrix[1].t().to(full_rank_grad.device)
        else:
            raise ValueError(f"Unknown proj_type: {pt}")
        return low, matrix

    def project_back(self, low_rank_grad):
        dev = low_rank_grad.device
        pt = self.proj_type
        if pt == "right":
            out = torch.matmul(low_rank_grad, self.ortho_matrix.to(dev))
        elif pt == "left":
            out = torch.matmul(self.ortho_matrix.to(dev), low_rank_grad)
        elif pt == "full":
            out = torch.matmul(
                self.ortho_matrix[0].to(dev), low_rank_grad
            ) @ self.ortho_matrix[1].to(dev)
        else:
            raise ValueError(f"Unknown proj_type: {pt}")
        return out * self.scale

    def _get_ortho(self, weights, type):
        if type == "right":
            return self._random_ortho(self.rank, weights.shape[1]).to(
                weights.data.device, weights.data.dtype
            )
        elif type == "left":
            return self._random_ortho(weights.shape[0], self.rank).to(
                weights.data.device, weights.data.dtype
            )
        raise ValueError("type should be left or right for random mode")

    @torch.no_grad()
    def _random_ortho(self, n, m):
        Z = torch.randn(n, m)
        U, _, Vh = torch.linalg.svd(Z, full_matrices=False)
        return U @ Vh


class GoLoreAdamW(Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-6,
        weight_decay=0.0,
        correct_bias=True,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "correct_bias": correct_bias,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable = None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Sparse gradients not supported")
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0

                matrix = None
                if "rank" in group:
                    if "projector" not in state:
                        state["projector"] = GoLoreProjector(
                            group["rank"],
                            update_proj_gap=group["update_proj_gap"],
                            scale=group["scale"],
                            proj_type=group["proj_type"],
                        )
                    grad, matrix = state["projector"].project(
                        grad,
                        state["step"],
                    )

                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = torch.zeros_like(grad)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

                if matrix is not None and "matrix" in state:
                    if state["projector"].proj_type == "left":
                        exp_avg = matrix.T @ (state["matrix"] @ exp_avg)
                    else:
                        exp_avg = (exp_avg @ state["matrix"]) @ matrix.T
                    state["exp_avg"] = exp_avg
                if matrix is not None:
                    state["matrix"] = matrix

                beta1, beta2 = group["betas"]
                state["step"] += 1

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                denom = exp_avg_sq.sqrt().add_(group["eps"])

                step_size = group["lr"]
                if group["correct_bias"]:
                    bc1 = 1.0 - beta1 ** state["step"]
                    bc2 = 1.0 - beta2 ** state["step"]
                    step_size = step_size * math.sqrt(bc2) / bc1

                norm_grad = exp_avg / denom
                if "rank" in group:
                    norm_grad = state["projector"].project_back(norm_grad)
                p.add_(norm_grad, alpha=-step_size)

                if group["weight_decay"] > 0.0:
                    p.add_(p, alpha=-group["lr"] * group["weight_decay"])
        return loss


@register_method("golore")
class GoLoreMethod(BaseMethod):
    def build_param_groups(self, model, args):
        extra = {
            "rank": args.rank,
            "update_proj_gap": args.update_proj_gap,
            "scale": args.galore_scale,
            "proj_type": args.proj_type,
        }
        groups, _ = build_param_groups(
            model,
            target_modules=args.target_modules,
            extra_group_kwargs=extra,
        )
        return groups

    def build_optimizer(self, param_groups, args):
        return GoLoreAdamW(
            param_groups,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
        )
