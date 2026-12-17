import types

import torch
from torch import nn


def projection_paths(i, n):
    root = f"model.layers.{i}."
    out = {}
    for x in ("q", "k", "v"):
        out[f"self_attn.{x}_proj"] = (
            root + f"pre_attn.pre_{x}_proj.cola_a",
            root + f"self_attn.post_{x}_proj.cola_b",
        )
    out["self_attn.o_proj"] = (
        root + "self_attn.pre_o_proj.cola_a",
        root + "post_attn.post_o_proj.cola_b",
    )
    for x in ("gate", "up"):
        out[f"mlp.{x}_proj"] = (
            root + f"pre_mlp.pre_{x}_proj.cola_a",
            root + f"self_mlp.post_{x}_proj.cola_b",
        )
    dest = (
        root + "post_mlp."
        if i == n - 1
        else f"model.layers.{i + 1}.last_layer_post_mlp."
    )
    out["mlp.down_proj"] = (
        root + "self_mlp.pre_down_proj.cola_a",
        dest + "post_down_proj.cola_b",
    )
    return out


def _scaled_up(self, x):
    return torch.matmul(x, self.cola_b) * self.factor_scale


class StrictStructureAC(nn.Module):
    def __init__(self, wrapped, kind, args):
        super().__init__()
        from para_eff_pt.utils.low_rank.cola_official.configuration_cola import (
            ColaConfig,
        )
        from para_eff_pt.utils.low_rank.cola_official.modeling_colam import (
            ColaMForCausalLM,
        )

        base = wrapped
        cfg = base.config.to_dict()
        cfg.pop("model_type", None)
        cfg.pop("architectures", None)
        cfg.update(
            rank=args.rank,
            use_cache=False,
            lr_act_type=getattr(args, "cola_lr_act", "silu"),
            only_lr_act=getattr(args, "cola_only_lr_act", False)
            if kind == "cola"
            else False,
            attn_implementation="sdpa",
        )
        config = ColaConfig(**cfg)
        config._attn_implementation = "sdpa"
        ref = next(base.parameters())
        target = ColaMForCausalLM(config).to(device=ref.device, dtype=ref.dtype)
        target_params = dict(target.named_parameters())
        mapped = set()
        pairs = []
        n = len(base.model.layers)
        with torch.no_grad():
            for i, layer in enumerate(base.model.layers):
                for name, (ap, bp) in projection_paths(i, n).items():
                    src = layer.get_submodule(name)
                    if kind == "cola":
                        a, b = src.cola_a, src.cola_b
                    else:
                        assert not src.trainable_scaling and args.lora_dropout == 0, (
                            "Unsupported stochastic/trainable scale"
                        )
                        a, b = src.lora_A.weight.T, src.lora_B.weight.T
                        up = target.get_submodule(bp.rsplit(".", 1)[0])
                        up.factor_scale = src._post_lora_scale()
                        up.forward = types.MethodType(_scaled_up, up)
                    target_params[ap].copy_(a)
                    target_params[bp].copy_(b)
                    mapped.update((ap, bp))
                    pairs.append((target_params[ap], target_params[bp]))
                if kind != "cola":
                    for mod in target.model.layers[i].modules():
                        if hasattr(mod, "cola_a") and hasattr(mod, "lr_act"):
                            mod.lr_act = nn.Identity()
            source_params = dict(base.named_parameters())
            for name, p in target_params.items():
                if name not in mapped:
                    assert (
                        name in source_params and source_params[name].shape == p.shape
                    ), name
                    p.copy_(source_params[name])
        assert sum(p.numel() for p in target.parameters()) == sum(
            p.numel() for p in base.parameters()
        )
        self.wrapped_model = target
        self._loro_colam_pairs = pairs
        self.config = config
        self.forward = target.forward
