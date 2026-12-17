import torch
from torch import Tensor

from para_eff_pt.core.base_method import BaseMethod, register_method
from para_eff_pt.core.gradient_handler import GradientHandler, register_handler
from para_eff_pt.core.param_groups import build_param_groups
from para_eff_pt.methods.projector_device import align_ortho_matrix


class FiRAProjector:
    def __init__(self, rank, update_proj_gap=200, alpha=1.0, proj_type="std"):
        self.rank = rank
        self.update_proj_gap = update_proj_gap
        self.alpha = alpha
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
        elif self.proj_type == "reverse_std":
            if full_rank_grad.shape[0] >= full_rank_grad.shape[1]:
                if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                    self.ortho_matrix = self._get_ortho(full_rank_grad, "left")
                return torch.matmul(self.ortho_matrix.t(), full_rank_grad)
            else:
                if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                    self.ortho_matrix = self._get_ortho(full_rank_grad, "right")
                return torch.matmul(full_rank_grad, self.ortho_matrix.t())
        elif self.proj_type == "right":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                self.ortho_matrix = self._get_ortho(full_rank_grad, "right")
            return torch.matmul(full_rank_grad, self.ortho_matrix.t())
        elif self.proj_type == "left":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                self.ortho_matrix = self._get_ortho(full_rank_grad, "left")
            return torch.matmul(self.ortho_matrix.t(), full_rank_grad)
        elif self.proj_type == "full":
            if self.ortho_matrix is None or iter % self.update_proj_gap == 0:
                self.ortho_matrix = self._get_ortho(full_rank_grad, "full")
            return (
                torch.matmul(self.ortho_matrix[0].t(), full_rank_grad)
                @ self.ortho_matrix[1].t()
            )
        raise ValueError(f"Unknown proj_type: {self.proj_type}")

    def project_back(self, low_rank_grad):
        self.ortho_matrix = align_ortho_matrix(self.ortho_matrix, low_rank_grad.device)
        if self.proj_type == "std":
            if low_rank_grad.shape[0] >= low_rank_grad.shape[1]:
                out = torch.matmul(low_rank_grad, self.ortho_matrix)
            else:
                out = torch.matmul(self.ortho_matrix, low_rank_grad)
        elif self.proj_type == "reverse_std":
            if low_rank_grad.shape[0] <= low_rank_grad.shape[1]:
                out = torch.matmul(self.ortho_matrix, low_rank_grad)
            else:
                out = torch.matmul(low_rank_grad, self.ortho_matrix)
        elif self.proj_type == "right":
            out = torch.matmul(low_rank_grad, self.ortho_matrix)
        elif self.proj_type == "left":
            out = torch.matmul(self.ortho_matrix, low_rank_grad)
        elif self.proj_type == "full":
            out = (
                torch.matmul(self.ortho_matrix[0], low_rank_grad) @ self.ortho_matrix[1]
            )
        else:
            raise ValueError(f"Unknown proj_type: {self.proj_type}")
        return out * self.alpha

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
        elif type == "full":
            A, B = U[:, :r], Vh[:r, :]
            if weights.data.dtype != torch.float:
                A, B = A.to(device, dtype), B.to(device, dtype)
            return [A, B]
        raise ValueError("type should be left, right or full")


@register_handler("fira")
class FiRAHandler(GradientHandler):
    def __init__(self, disable_nl: bool = False):
        self.disable_nl = disable_nl

    def project(self, grad: Tensor, state: dict, group: dict) -> Tensor:
        if "projector" not in state:
            state["projector"] = FiRAProjector(
                group["rank"],
                update_proj_gap=group["update_proj_gap"],
                alpha=group.get("scale", 1.0),
                proj_type=group.get("proj_type", "std"),
            )
        projected = state["projector"].project(grad, state["step"])
        state["projected_grad"] = projected
        return projected

    def apply_update(self, p, update, raw_grad, state, group):
        step_size = state.get("step_size", group["lr"])
        projected_grad = state["projected_grad"]

        subgrad = state["projector"].project_back(projected_grad)
        side = group["proj_type"]
        norm_dim = (
            0
            if side == "left"
            or (side == "std" and raw_grad.shape[0] < raw_grad.shape[1])
            else 1
        )
        scaling_factor = torch.norm(update, dim=norm_dim) / (
            torch.norm(projected_grad, dim=norm_dim) + 1e-8
        )
        if norm_dim == 1:
            scaling_factor = scaling_factor.unsqueeze(1)
        scaling_grad = (raw_grad - subgrad) * scaling_factor

        if not self.disable_nl:
            if "scaling_grad_nl" in state:
                sgn = torch.norm(scaling_grad)
                limiter = max(sgn / (state["scaling_grad_nl"] + 1e-8), 1.01) / 1.01
                scaling_grad = scaling_grad / limiter
                state["scaling_grad_nl"] = sgn / limiter
            else:
                state["scaling_grad_nl"] = torch.norm(scaling_grad)

        full_rank_update = state["projector"].project_back(update) + scaling_grad
        p.add_(full_rank_update, alpha=-step_size)


@register_method("fira")
class FiRAMethod(BaseMethod):
    def build_param_groups(self, model, args):
        groups, _ = build_param_groups(
            model,
            target_modules=args.target_modules,
            extra_group_kwargs={
                "rank": args.rank,
                "update_proj_gap": args.update_proj_gap,
                "scale": args.galore_scale,
                "proj_type": args.proj_type,
            },
        )
        return groups

    def get_gradient_handler(self, args):
        return FiRAHandler(disable_nl=getattr(args, "disable_nl", False))
