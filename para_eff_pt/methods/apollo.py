import math

import torch
from torch import Tensor

from para_eff_pt.core.base_method import BaseMethod, register_method
from para_eff_pt.core.gradient_handler import GradientHandler, register_handler
from para_eff_pt.core.param_groups import build_param_groups
from para_eff_pt.methods.projector_device import align_ortho_matrix


class _SVDProjector:
    def __init__(self, rank, update_proj_gap=200, scale=1.0, proj_type="std"):
        self.rank = rank
        self.update_proj_gap = update_proj_gap
        self.scale = scale
        self.ortho_matrix = None
        self.proj_type = proj_type

    def project(self, full_rank_grad, iter):
        self.ortho_matrix = align_ortho_matrix(self.ortho_matrix, full_rank_grad.device)
        if self.proj_type == "std":
            if full_rank_grad.shape[0] >= full_rank_grad.shape[1]:
                if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                    self.ortho_matrix = self._get_ortho(full_rank_grad, "right")
                return torch.matmul(full_rank_grad, self.ortho_matrix.t())
            else:
                if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                    self.ortho_matrix = self._get_ortho(full_rank_grad, "left")
                return torch.matmul(self.ortho_matrix.t(), full_rank_grad)
        elif self.proj_type == "right":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                self.ortho_matrix = self._get_ortho(full_rank_grad, "right")
            return torch.matmul(full_rank_grad, self.ortho_matrix.t())
        elif self.proj_type == "left":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                self.ortho_matrix = self._get_ortho(full_rank_grad, "left")
            return torch.matmul(self.ortho_matrix.t(), full_rank_grad)
        raise ValueError(f"Unknown proj_type: {self.proj_type}")

    def project_back(self, low_rank_grad):
        self.ortho_matrix = align_ortho_matrix(self.ortho_matrix, low_rank_grad.device)
        if (
            self.proj_type in ("std", "right")
            and low_rank_grad.shape[0] >= low_rank_grad.shape[1]
        ):
            out = torch.matmul(low_rank_grad, self.ortho_matrix)
        elif self.proj_type in ("std", "left"):
            out = torch.matmul(self.ortho_matrix, low_rank_grad)
        elif self.proj_type == "right":
            out = torch.matmul(low_rank_grad, self.ortho_matrix)
        else:
            out = torch.matmul(self.ortho_matrix, low_rank_grad)
        return out * self.scale

    def _get_ortho(self, weights, type):
        matrix = (
            weights.data.float() if weights.data.dtype != torch.float else weights.data
        )
        U, s, Vh = torch.linalg.svd(matrix, full_matrices=False)
        r = self.rank
        dtype, device = weights.data.dtype, weights.data.device
        if type == "right":
            B = Vh[:r, :]
            return B.to(device, dtype) if weights.data.dtype != torch.float else B
        elif type == "left":
            A = U[:, :r]
            return A.to(device, dtype) if weights.data.dtype != torch.float else A
        raise ValueError("type should be left or right")


_ADV_DEFAULT = 0xF


def _stable_randn(shape, seed, device=None, dtype=torch.float32):
    if device is None:
        device = torch.device("cpu")
    gen = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=gen, device=device, dtype=dtype)


def _next_seed(seed, adv=_ADV_DEFAULT):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, torch.iinfo(torch.int64).max, (adv,), generator=gen
    ).tolist()[-1]


class _RandomProjector:
    def __init__(self, rank, update_proj_gap=200, scale=1.0, proj_type="std", seed=0):
        self.rank = rank
        self.update_proj_gap = update_proj_gap
        self.scale = scale
        self.proj_type = proj_type
        self.ortho_matrix = None
        self.seed = seed

    def _update_ortho(self, full_rank_grad, proj_type):
        matrix = (
            full_rank_grad.data.float()
            if full_rank_grad.data.dtype != torch.float
            else full_rank_grad.data
        )
        r = self.rank
        if proj_type == "left":
            proj = _stable_randn(
                (matrix.shape[0], r), self.seed, matrix.device, matrix.dtype
            ) / math.sqrt(r)
        elif proj_type == "right":
            proj = _stable_randn(
                (r, matrix.shape[1]), self.seed, matrix.device, matrix.dtype
            ) / math.sqrt(r)
        else:
            raise ValueError("type should be left or right")
        if full_rank_grad.data.dtype != torch.float:
            proj = proj.to(full_rank_grad.data.device, full_rank_grad.data.dtype)
        self.ortho_matrix = proj
        self.seed = _next_seed(self.seed)

    def project(self, full_rank_grad, iter):
        self.ortho_matrix = align_ortho_matrix(self.ortho_matrix, full_rank_grad.device)
        if self.proj_type == "std":
            if full_rank_grad.shape[0] >= full_rank_grad.shape[1]:
                if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                    self._update_ortho(full_rank_grad, "right")
                return torch.matmul(full_rank_grad, self.ortho_matrix.t())
            else:
                if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                    self._update_ortho(full_rank_grad, "left")
                return torch.matmul(self.ortho_matrix.t(), full_rank_grad)
        elif self.proj_type == "right":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                self._update_ortho(full_rank_grad, "right")
            return torch.matmul(full_rank_grad, self.ortho_matrix.t())
        elif self.proj_type == "left":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                self._update_ortho(full_rank_grad, "left")
            return torch.matmul(self.ortho_matrix.t(), full_rank_grad)
        return full_rank_grad


@register_handler("apollo")
class ApolloHandler(GradientHandler):
    def __init__(
        self, scale_type="channel", scale=1.0, scale_front=False, disable_nl=False
    ):
        self.scale_type = scale_type
        self.scale = scale
        self.scale_front = scale_front
        self.disable_nl = disable_nl
        self._param_counter = 0

    def _make_projector(self, group, state):
        proj = group.get("proj", "random")
        rank = group["rank"]
        kwargs = dict(
            update_proj_gap=group["update_proj_gap"],
            scale=group.get("scale", self.scale),
            proj_type=group.get("proj_type", "std"),
        )
        if proj == "svd":
            return _SVDProjector(rank, **kwargs)
        return _RandomProjector(rank, **kwargs, seed=state.get("seed", 0))

    def project(self, grad: Tensor, state: dict, group: dict) -> Tensor:
        if "seed" not in state:
            self._param_counter += 1
            state["seed"] = self._param_counter
        if "projector" not in state:
            state["projector"] = self._make_projector(group, state)

        side = group["proj_type"]
        state["norm_dim"] = (
            0
            if side == "left" or (side == "std" and grad.shape[0] < grad.shape[1])
            else 1
        )
        projected = state["projector"].project(grad, state["step"])
        state["projected_grad"] = projected
        return projected

    def apply_update(self, p, update, raw_grad, state, group):
        step_size = state.get("step_size", group["lr"])
        projected_grad = state["projected_grad"]
        norm_dim = state["norm_dim"]
        scale = group.get("scale", self.scale)
        scale_type = group.get("scale_type", self.scale_type)

        if scale_type == "channel":
            factor = torch.norm(update, dim=norm_dim) / (
                torch.norm(projected_grad, dim=norm_dim) + 1e-8
            )
            if norm_dim == 1:
                factor = factor.unsqueeze(1)
        else:
            factor = torch.norm(update) / (torch.norm(projected_grad) + 1e-8)

        scaled_grad = raw_grad * factor
        if self.scale_front:
            scaled_grad *= math.sqrt(scale)

        if not self.disable_nl:
            if "scaled_grad_nl" in state:
                sgn = torch.norm(scaled_grad)
                limiter = max(sgn / (state["scaled_grad_nl"] + 1e-8), 1.01) / 1.01
                scaled_grad = scaled_grad / limiter
                state["scaled_grad_nl"] = sgn / limiter
            else:
                state["scaled_grad_nl"] = torch.norm(scaled_grad)

        if not self.scale_front:
            scaled_grad *= math.sqrt(scale)

        p.add_(scaled_grad, alpha=-step_size)


@register_method("apollo")
class ApolloMethod(BaseMethod):
    def build_param_groups(self, model, args):
        groups, _ = build_param_groups(
            model,
            target_modules=args.target_modules,
            extra_group_kwargs={
                "rank": args.rank,
                "update_proj_gap": args.update_proj_gap,
                "scale": args.apollo_scale,
                "proj_type": args.proj_type,
                "proj": args.proj,
                "scale_type": args.scale_type,
            },
        )
        return groups

    def get_gradient_handler(self, args):
        return ApolloHandler(
            scale_type=args.scale_type,
            scale=args.apollo_scale,
            scale_front=args.scale_front,
            disable_nl=args.disable_nl,
        )
