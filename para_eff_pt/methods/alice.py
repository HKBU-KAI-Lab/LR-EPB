from __future__ import annotations

import math

import torch
from torch.optim import Optimizer

from para_eff_pt.core.base_method import BaseMethod, register_method
from para_eff_pt.methods._alice_basis import (
    alice_compensation,
    alice_switch_from_gradient,
)


class AliceOptimizer(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        rank: int = 32,
        update_interval: int = 200,
        leading_basis: int = 16,
        beta1: float = 0.9,
        beta2: float = 0.999,
        beta3: float = 0.95,
        alpha_scale: float = 1.0,
        alpha_c: float = 1.0,
        gamma: float = 1.0,
        comp_ema_beta: float = 0.9,
        eps: float = 1e-8,
    ):
        defaults = dict(lr=lr, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.rank = rank
        self.update_interval = update_interval
        self.leading_basis = leading_basis
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = beta3
        self.alpha_scale = alpha_scale
        self.alpha_c = alpha_c
        self.gamma = gamma
        self.comp_ema_beta = comp_ema_beta
        self.eps = eps
        self._global_step = 0

    def state_dict(self):
        result = super().state_dict()
        result["alice_completed_updates"] = self._global_step
        return result

    def load_state_dict(self, state_dict):
        payload = dict(state_dict)
        self._global_step = int(payload.pop("alice_completed_updates", 0))
        return super().load_state_dict(payload)

    @staticmethod
    @torch.no_grad()
    def _adam_like_elementwise(
        optimizer_state: dict,
        p: torch.Tensor,
        g: torch.Tensor,
        *,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
    ) -> None:
        if "exp_avg" not in optimizer_state:
            optimizer_state["step"] = 0
            optimizer_state["exp_avg"] = torch.zeros_like(g)
            optimizer_state["exp_avg_sq"] = torch.zeros_like(g)
        optimizer_state["step"] += 1
        optimizer_state["exp_avg"].mul_(beta1).add_(g, alpha=1 - beta1)
        optimizer_state["exp_avg_sq"].mul_(beta2).addcmul_(g, g, value=1 - beta2)
        bc1 = 1 - beta1 ** optimizer_state["step"]
        bc2 = 1 - beta2 ** optimizer_state["step"]
        step_size = lr * math.sqrt(bc2) / bc1
        denom = optimizer_state["exp_avg_sq"].sqrt().add_(eps)
        p.addcdiv_(optimizer_state["exp_avg"], denom, value=-step_size)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._global_step += 1
        t = self._global_step
        self.basis_initializations = set()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            r = group.get("alice_rank", self.rank)
            K = group.get("alice_update_interval", self.update_interval)
            l = group.get("alice_leading_basis", self.leading_basis)

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError(
                        "AliceOptimizer does not support sparse gradients."
                    )

                if g.dim() == 2 and group.get("alice_apply", True):
                    m, n = g.shape
                    st = self.state[p]
                    if "u" not in st:
                        st["q_tilde"] = torch.zeros(
                            r, r, device=g.device, dtype=g.dtype
                        )
                        st["m"] = torch.zeros(r, n, device=g.device, dtype=g.dtype)
                        st["v"] = torch.zeros(r, n, device=g.device, dtype=g.dtype)
                        st["p"] = None
                        st["phi"] = 0.0
                        st["u"] = torch.zeros(m, r, device=g.device, dtype=g.dtype)

                    u = st["u"]
                    if t == 1 or (K > 0 and t % K == 0):
                        st["u"].copy_(
                            alice_switch_from_gradient(
                                g,
                                r,
                                l,
                                u,
                                st["q_tilde"],
                                self.beta3,
                                self.eps,
                                on_initialize=lambda p=p: (
                                    self.basis_initializations.add(p)
                                ),
                            )
                        )
                        u = st["u"]

                    sigma = u.t().mm(g)
                    st["q_tilde"].mul_(self.beta3).addmm_(
                        sigma, sigma.t(), alpha=1.0 - self.beta3
                    )
                    st["m"].mul_(self.beta1).add_(sigma, alpha=1.0 - self.beta1)
                    st["v"].mul_(self.beta2).add_(sigma.pow(2), alpha=1.0 - self.beta2)
                    omega = st["m"] / st["v"].clamp_min(self.eps).sqrt()

                    dc, p_new, phi_new = alice_compensation(
                        g,
                        u,
                        st["p"],
                        st["phi"],
                        self.gamma,
                        self.comp_ema_beta,
                        self.eps,
                    )
                    st["p"] = p_new
                    st["phi"] = phi_new

                    upd_main = u.mm(omega)
                    upd = self.alpha_scale * (upd_main + self.alpha_c * dc)
                    p.add_(upd, alpha=-lr)
                else:
                    self._adam_like_elementwise(
                        self.state[p],
                        p,
                        g,
                        lr=lr,
                        beta1=self.beta1,
                        beta2=group.get("adam_beta2", 0.999),
                        eps=self.eps,
                    )

                if wd > 0:
                    p.add_(p, alpha=-lr * wd)
        return loss


@register_method("alice")
class AliceMethod(BaseMethod):
    def build_param_groups(self, model, args):
        eligible, other = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            apply = p.ndim == 2 and (
                "self_attn." in name
                or ".mlp." in name
                or name.endswith("lm_head.weight")
            )
            (eligible if apply else other).append(p)
        return [
            {"params": eligible, "alice_apply": True},
            {
                "params": other,
                "alice_apply": False,
                "adam_beta2": args.alice_adam_beta2,
            },
        ]

    def build_optimizer(self, param_groups, args):
        b1 = args.beta1
        for g in param_groups:
            g["alice_rank"] = args.alice_rank
            g["alice_update_interval"] = args.alice_update_interval
            g["alice_leading_basis"] = args.alice_leading_basis
        return AliceOptimizer(
            param_groups,
            lr=args.lr,
            weight_decay=args.weight_decay,
            rank=args.alice_rank,
            update_interval=args.alice_update_interval,
            leading_basis=args.alice_leading_basis,
            beta1=b1,
            beta2=args.beta2,
            beta3=args.alice_beta3,
            alpha_scale=args.alice_alpha_scale,
            alpha_c=args.alice_alpha_c,
            gamma=args.alice_gamma,
            comp_ema_beta=args.alice_comp_beta,
            eps=args.eps,
        )
