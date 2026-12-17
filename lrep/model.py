import torch
from transformers import LlamaConfig

import para_eff_pt.methods
from para_eff_pt.core.base_method import get_method
from para_eff_pt.core.composable_optimizer import ComposableOptimizer
from para_eff_pt.peft_pretraining.modeling_llama import LlamaForCausalLM

from .protocol import INTERNAL, architecture


def build(a, device="cpu", dtype=torch.bfloat16, checkpoint="base", config=None):
    if checkpoint not in ("base", "ac", "gcp"):
        raise ValueError(checkpoint)
    cfg = LlamaConfig(**(config or architecture(a.size)))
    method = get_method(INTERNAL.get(a.method, a.method))
    base = LlamaForCausalLM(cfg).to(device=device, dtype=dtype)
    if checkpoint == "gcp":
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model = method.wrap_model(base, a)
    if checkpoint == "ac":
        from para_eff_pt.utils.strict_structure_ac import StrictStructureAC

        if a.method not in ("loro", "vanilla", "cola"):
            raise ValueError("Unsupported AC method")
        model = StrictStructureAC(model, INTERNAL.get(a.method, a.method), a)
    return model.to(device=device, dtype=dtype), method


def optimizer(model, method, a):
    groups = method.build_param_groups(model, a)
    custom = method.build_optimizer(groups, a)
    if custom is not None:
        return custom
    return ComposableOptimizer(
        groups,
        kernel=method.get_momentum_kernel(a),
        handler=method.get_gradient_handler(a),
        lr=a.lr,
        weight_decay=a.weight_decay,
        betas=(a.beta1, a.beta2),
        eps=a.eps,
        correct_bias=True,
    )
