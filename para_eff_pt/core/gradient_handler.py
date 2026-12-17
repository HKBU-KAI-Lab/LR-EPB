from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor


HANDLER_REGISTRY: dict[str, type["GradientHandler"]] = {}


def register_handler(name: str):

    def decorator(cls: type[GradientHandler]) -> type[GradientHandler]:
        if name in HANDLER_REGISTRY:
            raise ValueError(
                f"Handler '{name}' already registered by {HANDLER_REGISTRY[name].__name__}, "
                f"cannot register {cls.__name__} again."
            )
        cls.handler_name = name
        HANDLER_REGISTRY[name] = cls
        return cls

    return decorator


def get_handler(name: str) -> "GradientHandler":
    if name not in HANDLER_REGISTRY:
        available = ", ".join(sorted(HANDLER_REGISTRY.keys())) or "(empty)"
        raise ValueError(f"Unknown gradient handler '{name}'. Available: {available}")
    return HANDLER_REGISTRY[name]()


class GradientHandler(ABC):
    handler_name: str = "base"

    @abstractmethod
    def project(self, grad: Tensor, state: dict, group: dict) -> Tensor: ...

    @abstractmethod
    def apply_update(
        self,
        p: torch.nn.Parameter,
        update: Tensor,
        raw_grad: Tensor,
        state: dict,
        group: dict,
    ) -> None: ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"
