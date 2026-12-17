from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor


KERNEL_REGISTRY: dict[str, type["MomentumKernel"]] = {}


def register_kernel(name: str):

    def decorator(cls: type[MomentumKernel]) -> type[MomentumKernel]:
        if name in KERNEL_REGISTRY:
            raise ValueError(
                f"Kernel '{name}' already registered by {KERNEL_REGISTRY[name].__name__}, "
                f"cannot register {cls.__name__} again."
            )
        cls.kernel_name = name
        KERNEL_REGISTRY[name] = cls
        return cls

    return decorator


def get_kernel(name: str) -> "MomentumKernel":
    if name not in KERNEL_REGISTRY:
        available = ", ".join(sorted(KERNEL_REGISTRY.keys())) or "(empty)"
        raise ValueError(f"Unknown momentum kernel '{name}'. Available: {available}")
    return KERNEL_REGISTRY[name]()


class MomentumKernel(ABC):
    kernel_name: str = "base"

    @abstractmethod
    def init_state(self, grad: Tensor, state: dict, group: dict) -> None: ...

    @abstractmethod
    def step(self, grad: Tensor, state: dict, group: dict) -> Tensor: ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"
