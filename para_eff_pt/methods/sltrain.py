import math
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter

from para_eff_pt.core.base_method import BaseMethod, register_method


def _sparse_linear_forward(input, lora_B, lora_A, dv, di, bias=None):
    device = input.device
    W = lora_B.to(device).mm(lora_A.to(device, lora_B.dtype))
    W.view(-1).scatter_add_(0, di.to(device, torch.int64), dv.to(device, W.dtype))
    return F.linear(input, W.to(device), None if bias is None else bias.to(device))


def _sparse_linear_backward(
    output_grad,
    input,
    lora_B,
    lora_A,
    dv,
    di,
    in_ng,
    B_ng,
    A_ng,
    dv_ng,
    bias_ng,
    bias=None,
):
    device = input.device
    W = lora_B.to(device).mm(lora_A.to(device, lora_B.dtype))
    di = di.to(device, torch.int64)
    W.view(-1).scatter_add_(0, di, dv.to(device, W.dtype))

    og2 = output_grad.reshape(-1, output_grad.size(-1)).to(device)
    in2 = input.view(-1, input.size(-1)).to(device)

    ig = og2.mm(W.to(og2.dtype)).view_as(input) if in_ng else None
    Ag = lora_B.t().to(device).mm(og2.t().mm(in2)) if A_ng else None
    Bg = og2.t().mm(in2).mm(lora_A.t().to(device)) if B_ng else None
    dvg = None
    if dv_ng:
        wg = og2.t().mm(in2.to(og2.dtype))
        dvg = wg.view(-1).gather(0, di)
    bg = og2.sum(0) if bias is not None and bias_ng else None
    return ig, Bg, Ag, dvg, None, bg


class _SparseLinearME(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, lora_B, lora_A, dv, di, bias=None):
        if bias is not None:
            ctx.save_for_backward(input, lora_B, lora_A, dv, di, bias)
        else:
            ctx.save_for_backward(input, lora_B, lora_A, dv, di)
        return _sparse_linear_forward(
            input,
            lora_B.to(input.device),
            lora_A.to(input.device),
            dv.to(input.device),
            di.to(input.device),
            bias.to(input.device) if bias is not None else None,
        )

    @staticmethod
    def backward(ctx, grad_output):
        saved = ctx.saved_tensors
        bias = saved[5] if len(saved) > 5 else None
        return _sparse_linear_backward(
            grad_output,
            saved[0],
            saved[1],
            saved[2],
            saved[3],
            saved[4],
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.needs_input_grad[2],
            ctx.needs_input_grad[3],
            len(saved) > 5 and ctx.needs_input_grad[5],
            bias,
        )


class _LoRaSparseLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, lora_B, lora_A, dv, di, bias):
        ctx.save_for_backward(input, lora_B, lora_A, dv, di, bias)
        return _SparseLinearME.apply(input, lora_B, lora_A, dv, di, bias)

    @staticmethod
    def backward(ctx, output_grad):
        return _SparseLinearME.backward(ctx, output_grad)


class SpLoRaLinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        r,
        sp_ratio=0.03,
        sp_type="random",
        *,
        lora_alpha=1,
        lora_dropout=0.0,
        trainable_scaling=False,
        random_subspace=False,
        bias=True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError("r must be positive")
        if not 0 < sp_ratio < 1:
            raise ValueError("sp_ratio must be in (0, 1)")

        if bias:
            self.bias = Parameter(
                torch.zeros(
                    out_features, device=device, dtype=dtype, requires_grad=True
                )
            )
            nn.init.uniform_(
                self.bias, -1 / math.sqrt(out_features), 1 / math.sqrt(out_features)
            )
        else:
            self.register_parameter("bias", None)

        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.random_subspace = random_subspace
        self.trainable_scaling = trainable_scaling
        self.sp_ratio = sp_ratio
        self.sp_type = sp_type
        self.device = device
        self.dtype = dtype

        self.lora_A = nn.Parameter(
            torch.empty(r, in_features, dtype=dtype, device=device),
            requires_grad=not random_subspace,
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(
            torch.empty(out_features, r, dtype=dtype, device=device)
        )
        nn.init.zeros_(self.lora_B)

        if trainable_scaling:
            self.scaling = nn.Parameter(torch.tensor([1.0], device=device, dtype=dtype))
        else:
            self.scaling = lora_alpha / r

        if sp_type.lower() == "random":
            indices, values, shape = self._init_sparse(
                in_features, out_features, sp_ratio, device, dtype
            )
            self.shape = shape
            self.register_buffer("sparse_index", indices.to(device))
            self.sparse_value = Parameter(values.to(device), requires_grad=True)

    @staticmethod
    def _init_sparse(in_f, out_f, sp_ratio, device, dtype):
        total = in_f * out_f
        k = int(sp_ratio * total)
        idx = torch.sort(torch.randperm(total)[:k])[0].to(device)
        vals = torch.empty(k, device=device, dtype=dtype)
        nn.init.uniform_(vals, -1 / math.sqrt(in_f), 1 / math.sqrt(in_f))
        return idx, vals, [out_f, in_f]

    def _post_lora_scale(self):
        return self.scaling.tanh() if self.trainable_scaling else self.scaling

    def forward(self, x: Tensor):
        out = 0
        if self.sp_type.lower() == "random":
            out += _LoRaSparseLinear.apply(
                x,
                self.lora_B,
                self.lora_A * self._post_lora_scale(),
                self.sparse_value,
                self.sparse_index,
                self.bias,
            )
        return out

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.r}, sparsity={self.sp_ratio}, bias={self.bias is not None}"
        )


@dataclass
class _SpLoRaConfig:
    r: int
    lora_alpha: int
    lora_dropout: float
    sp_ratio: float
    sp_type: str
    target_modules: List[str]
    trainable_scaling: bool = False
    random_subspace: bool = False


class SpLoRaModel(nn.Module):
    def __init__(
        self,
        model,
        *,
        target_modules,
        r=128,
        lora_alpha=32,
        lora_dropout=0.0,
        sp_ratio=0.03,
        sp_type="random",
        trainable_scaling=False,
        random_subspace=False,
    ):
        if r < 0:
            raise ValueError("r must be nonneg")
        if not 0 < sp_ratio < 1:
            raise ValueError("sp_ratio must be in (0,1)")
        super().__init__()
        self.wrapped_model = model
        self.forward = model.forward
        self._config = _SpLoRaConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            sp_ratio=sp_ratio,
            sp_type=sp_type,
            target_modules=target_modules,
            random_subspace=random_subspace,
        )
        tgt = [target_modules] if isinstance(target_modules, str) else target_modules
        for name, module in self.wrapped_model.named_modules():
            if not isinstance(module, nn.Linear) or not any(k in name for k in tgt):
                continue
            new = SpLoRaLinear(
                module.in_features,
                module.out_features,
                r=r,
                sp_ratio=sp_ratio,
                sp_type=sp_type,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                trainable_scaling=trainable_scaling,
                random_subspace=random_subspace,
                bias=module.bias is not None,
                device=module.weight.device,
                dtype=module.weight.dtype,
            )
            module.weight = None
            del module
            parent_name = ".".join(name.split(".")[:-1])
            parent = self.wrapped_model.get_submodule(parent_name)
            setattr(parent, name.split(".")[-1], new)
        torch.cuda.empty_cache()


@register_method("sltrain")
class SLTrainMethod(BaseMethod):
    def wrap_model(self, model: nn.Module, args):
        return SpLoRaModel(
            model,
            r=args.rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=args.target_modules,
            trainable_scaling=args.train_scaling,
            sp_ratio=args.sp_ratio,
            sp_type=args.sp_type,
            random_subspace=args.random_subspace,
        )
