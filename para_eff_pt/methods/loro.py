import math

import torch

from para_eff_pt.core.base_method import BaseMethod, register_method


class LOROOptimizer(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-6,
        weight_decay=0,
        update_k=500,
    ):
        super().__init__(
            params,
            dict(
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                update_k=update_k,
            ),
        )
        self.n_step = 0
        self.update_k = update_k
        self.is_exact = False

    def state_dict(self):
        d = super().state_dict()
        d["loro_completed_updates"] = self.n_step
        return d

    def load_state_dict(self, state_dict):
        d = dict(state_dict)
        self.n_step = int(d.pop("loro_completed_updates", 0))
        super().load_state_dict(d)

    def _direction(self, p, group):
        st = self.state[p]
        g = p.grad
        b1, b2 = group["betas"]
        if not st:
            st.update(
                step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p)
            )
        st["step"] += 1
        st["exp_avg"].mul_(b1).add_(g, alpha=1 - b1)
        st["exp_avg_sq"].mul_(b2).addcmul_(g, g, value=1 - b2)
        lr = group["lr"] * math.sqrt(1 - b2 ** st["step"]) / (1 - b1 ** st["step"])
        return st["exp_avg"] / (st["exp_avg_sq"].sqrt() + group["eps"]), lr

    @torch.no_grad()
    def step(self, closure=None):
        from types import SimpleNamespace

        from para_eff_pt.methods._loro_official_update import get_loro_update_fn

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.n_step += 1
        self.is_exact = False
        update = get_loro_update_fn("loro")
        refresh = False
        for group in self.param_groups:
            ps = group["params"]
            if group.get("is_loro", False):
                assert len(ps) % 2 == 0, "LORO requires ordered A,B pairs"
                exact = self.n_step % group["update_k"] == 0
                refresh = refresh or exact
                self.is_exact = self.is_exact or exact
                for a, b in zip(ps[::2], ps[1::2]):
                    if a.grad is None and b.grad is None:
                        continue
                    assert a.grad is not None and b.grad is not None
                    da, lra = self._direction(a, group)
                    db, lrb = self._direction(b, group)
                    colam = group.get("cola_layout", False)
                    n = a if colam else a.T
                    m = b.T if colam else b
                    scale = group["lr_scaler"]
                    state = {
                        m: {"lr": lrb, "lr_scaler": scale, "wd": group["weight_decay"]},
                        n: {"lr": lra, "lr_scaler": scale, "wd": group["weight_decay"]},
                    }
                    mn, nn = update(
                        SimpleNamespace(state=state),
                        m,
                        n,
                        db.T if colam else db,
                        da if colam else da.T,
                        exact,
                    )
                    b.copy_(mn.T if colam else mn)
                    a.copy_(nn if colam else nn.T)
            else:
                for p in ps:
                    if p.grad is None:
                        continue
                    direction, lr = self._direction(p, group)
                    p.add_(direction, alpha=-lr)
                    if group["weight_decay"]:
                        p.add_(p, alpha=-group["lr"] * group["weight_decay"])
        if refresh:
            self.state.clear()
        return loss


@register_method("loro")
class LOROMethod(BaseMethod):
    def wrap_model(self, model, args):
        from para_eff_pt.utils.low_rank.factors import factorize

        return factorize(model, args)

    def build_param_groups(self, model, args):
        from para_eff_pt.utils.low_rank.factors import LinearFactors

        transposed = hasattr(model, "_loro_colam_pairs")
        pairs = (
            model._loro_colam_pairs
            if transposed
            else [
                (layer.lora_A.weight, layer.lora_B.weight)
                for layer in model.modules()
                if isinstance(layer, LinearFactors)
            ]
        )
        paired = [p for pair in pairs for p in pair]
        seen = {id(p) for p in paired}
        if not paired or len(seen) != len(paired):
            raise ValueError("Expected disjoint factor pairs")
        return [
            {
                "params": [
                    p
                    for p in model.parameters()
                    if p.requires_grad and id(p) not in seen
                ]
            },
            {
                "params": paired,
                "is_loro": True,
                "lr_scaler": args.rank / model.config.hidden_size,
                "cola_layout": transposed,
                "update_k": args.cycle_length,
            },
        ]

    def build_optimizer(self, param_groups, args):
        return LOROOptimizer(
            param_groups,
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
            weight_decay=args.weight_decay,
            update_k=args.cycle_length,
        )
