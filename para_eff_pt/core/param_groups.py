from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn


def _default_param_extractor(module: nn.Module) -> Optional[torch.nn.Parameter]:
    cls_name = module.__class__.__name__
    if cls_name in ("SpLoRaLinear", "Restart_LoRaLinear"):
        return getattr(module, "lora_A", None)
    if isinstance(module, nn.Linear):
        return module.weight
    return None


def build_param_groups(
    model: nn.Module,
    target_modules: Sequence[str] = ("attn", "mlp", "attention"),
    extra_group_kwargs: Optional[Dict[str, Any]] = None,
    param_extractor: Callable[
        [nn.Module], Optional[torch.nn.Parameter]
    ] = _default_param_extractor,
    module_filter: Optional[Callable[[str, nn.Module], bool]] = None,
) -> List[Dict[str, Any]]:
    if extra_group_kwargs is None:
        extra_group_kwargs = {}

    special_params: List[torch.nn.Parameter] = []

    for module_name, module in model.named_modules():
        if module_filter is not None:
            if not module_filter(module_name, module):
                continue
        else:
            cls_name = module.__class__.__name__
            if not (
                isinstance(module, nn.Linear)
                or cls_name in ("SpLoRaLinear", "Restart_LoRaLinear")
            ):
                continue

        if not any(key in module_name for key in target_modules):
            continue

        param = param_extractor(module)
        if param is not None:
            special_params.append(param)

    id_special = [id(p) for p in special_params]
    regular_params = [p for p in model.parameters() if id(p) not in id_special]

    special_group = {"params": special_params, **extra_group_kwargs}
    return [{"params": regular_params}, special_group], id_special
