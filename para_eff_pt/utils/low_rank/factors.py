import math

import torch
from torch import nn


def loro_projections(source, rank, init_type):
    init = {"xavier": nn.init.xavier_normal_, "kaiming": nn.init.kaiming_normal_}[
        init_type
    ]
    weight_in = torch.randn(source.in_features, rank).to(source.weight)
    weight_out = torch.randn(source.out_features, rank).to(source.weight)
    init(weight_in)
    init(weight_out)
    a = nn.Linear(source.in_features, rank, bias=False, device="meta")
    b = nn.Linear(rank, source.out_features, bias=False, device="meta")
    a.weight = nn.Parameter(weight_in.T.contiguous())
    b.weight = nn.Parameter(weight_out)
    return a, b


class LinearFactors(nn.Module):
    def __init__(self, source, args):
        super().__init__()
        if args.method == "loro":
            self.lora_A, self.lora_B = loro_projections(
                source, args.rank, args.init_type
            )
        else:
            self.lora_A = nn.Linear(source.in_features, args.rank, bias=False)
            self.lora_B = nn.Linear(args.rank, source.out_features, bias=False)
            for projection in (self.lora_A, self.lora_B):
                if args.init_type == "xavier":
                    nn.init.xavier_uniform_(projection.weight)
                elif args.init_type == "kaiming":
                    nn.init.kaiming_uniform_(projection.weight, a=math.sqrt(5))
                else:
                    raise ValueError(args.init_type)
        self.dropout = nn.Dropout(args.lora_dropout)
        self.trainable_scaling = args.train_scaling
        if self.trainable_scaling:
            self.scaling = nn.Parameter(torch.ones(1))
        else:
            self.scaling = args.lora_alpha / args.rank
        self.to(source.weight)

    def _post_lora_scale(self):
        return self.scaling.tanh() if self.trainable_scaling else self.scaling

    def _inner_lowrank(self, x):
        return self.lora_A(self.dropout(x))

    def forward(self, x):
        return self.lora_B(self._inner_lowrank(x)) * self._post_lora_scale()


class ActivatedFactors(nn.Module):
    def __init__(self, source, args):
        super().__init__()
        n, m = source.in_features, source.out_features
        scale = args.rank ** (-0.25) * ((n + m) ** (-0.5)) ** 0.5
        self.cola_a = nn.Parameter(
            (torch.randn(n, args.rank) * scale).to(source.weight)
        )
        self.cola_b = nn.Parameter(
            (torch.randn(args.rank, m) * scale).to(source.weight)
        )
        self.lr_act = {"silu": nn.SiLU, "gelu": nn.GELU, "relu": nn.ReLU}[
            args.cola_lr_act
        ]()

    def _inner(self, x):
        return self.lr_act(x @ self.cola_a)

    def forward(self, x):
        return self._inner(x) @ self.cola_b


def factorize(model, args):
    kind = ActivatedFactors if args.method == "cola" else LinearFactors
    count = 0
    for name, layer in list(model.named_modules()):
        parent, _, leaf = name.rpartition(".")
        if leaf in args.target_modules and isinstance(layer, nn.Linear):
            if layer.bias is not None:
                raise ValueError("Expected bias-free projections")
            setattr(model.get_submodule(parent), leaf, kind(layer, args))
            count += 1
    if count != len(model.model.layers) * len(args.target_modules):
        raise ValueError("Missing projection")
    if args.method == "cola" and args.cola_only_lr_act:
        for block in model.model.layers:
            block.mlp.act_fn = nn.Identity()
    return model
