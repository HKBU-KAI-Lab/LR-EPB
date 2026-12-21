# Training methods

[LR-EPB](../../README.md) · [Built-in methods](#choose-a-method) · [Add your own method](#add-your-own-method) · [Compare methods](#compare-your-variant-with-the-original) · [Custom optimizer](#add-an-optimizer) · [Tests](../../benchmarks/README.md#tests)

[train.py](../../train.py) and [benchmark.py](../../benchmark.py) share the same [method registry](../core/base_method.py). Run the examples from the repository root after [installation](../../lrep/README.md#install).

## Choose a method

Pass a name from the first column to `--method`. Use `--rank` for factorization and projection methods. [Figure 1](../../assets/figure1.png) groups methods by where they use low rank.

| Method | What changes | Options |
| --- | --- | --- |
| [full](full_rank.py) | Full-size AdamW | `--cycle-length`, `--restart-warmup-steps` |
| [sinkgd](sinkgd.py) | Gradient normalization | `--sinkhorn-iters`, `--sink-lr-scale`, `--sinkgd-eps` |
| [galore](galore.py), [golore](golore.py), [fira](fira.py) | Gradient projection | `--proj-type`, `--projection-scale`, `--update-proj-gap` |
| [alice](alice.py) | Subspace updates | `--alice-update-interval`, `--alice-leading-basis` |
| [apollo](apollo.py) | Projection and scaling | `--apollo-proj`, `--apollo-scale-type`, `--apollo-scale-front` |
| [relora](relora.py) | Periodic low-rank merges | `--merge-interval`, `--lora-alpha`, `--dense-steps` |
| [vanilla](lorafa.py) | Two learned factors per weight | `--init-type`, `--lora-alpha`, `--lora-dropout` |
| [sltrain](sltrain.py) | Low-rank and sparse weights | `--sparse-ratio`, `--random-subspace`, `--train-scaling` |
| [cola](cola.py) | Activation between factors | `--cola-lr-act`, `--cola-only-lr-act` |
| [loro](loro.py) | Riemannian updates to factor pairs | `--exact-interval`, `--init-type`, `--lora-alpha` |

APOLLO also accepts `--proj-type`, `--projection-scale` and `--update-proj-gap`. For Alice, [optimizer settings](../../lrep/options.py) include `--alice-beta3`, `--alice-adam-beta2`, `--alice-alpha-scale`, `--alice-alpha-c`, `--alice-gamma` and `--alice-comp-beta`.

To test a custom GaLore configuration, select just the query and value projections and pass the same rank, learning rate and target modules to both scripts.

```bash
python train.py --method galore --rank 128 --target-modules q_proj v_proj \
  --lr 0.01 --out runs/galore-qv

python benchmark.py throughput --method galore --rank 128 --target-modules q_proj v_proj \
  --lr 0.01 --out outputs/galore-qv.json
```

## Add your own method

Each tutorial extends a built-in method under a new name. You can then compare your variant with the original using the same training and evaluation scripts.

| Where low rank enters | Example | What to change |
| --- | --- | --- |
| [Model weights](#model-weights) | Learn a scale for each rank component in Vanilla LR | Replace selected linear layers in `wrap_model`. |
| [Weight updates](#weight-updates) | Train the two ReLoRA factors at different learning rates | Define parameter groups in `build_param_groups`. Use `on_step_begin` for merges. |
| [Optimizer state](#optimizer-state) | Clip projected gradients before GaLore updates its moments | Customize the gradient handler returned by `get_gradient_handler`. |

### Register a method

Pick one example below. The examples use new names that you register in your checkout.

1. Save the Python class in the file named in the example. Import the module in [`para_eff_pt/methods/__init__.py`](__init__.py) so its `@register_method` decorator runs. For example, add `rank_gain,` inside `from . import (...)`.
2. Add the same name as a string, such as `"rank_gain"`, to `METHODS` in [`lrep/protocol.py`](../../lrep/protocol.py). This makes it available to both command-line tools.
3. Reuse the original method’s arguments. In [`resolve_settings`](../../lrep/options.py), insert the following lines just **before** `projected = method in (...)`. Keep the entries for the examples you implement.

```python
method = {
    "rank_gain": "vanilla",
    "fast_b": "relora",
    "clipped_galore": "galore",
}.get(method, method)
```

At this point `a.method` already holds the new name. The local variable `method` selects the options and defaults. Leave `a.method` unchanged so the [model builder](../../lrep/model.py) calls your class and checkpoints keep the new name. For a new flag, add it to `add_optimizer_options` and read it with `take` in `resolve_settings`.

The CPU examples below use [four training documents and one validation document](../../lrep/README.md#custom-data). Run the command for your method after completing its integration steps.

### Model weights

[Vanilla LR](lorafa.py) represents each selected weight with two factors. In this example, each of the `rank` intermediate features gets a trainable gain. Initializing the gains to one preserves the original forward pass.

Create `para_eff_pt/methods/rank_gain.py` and [register](#register-a-method) `rank_gain`.

```python
from torch import nn

from para_eff_pt.core.base_method import BaseMethod, register_method
from para_eff_pt.utils.low_rank.factors import LinearFactors


class GainFactors(LinearFactors):
    def __init__(self, source, args):
        super().__init__(source, args)
        self.gain = nn.Parameter(self.lora_A.weight.new_ones(args.rank))

    def _inner_lowrank(self, x):
        return super()._inner_lowrank(x) * self.gain


@register_method("rank_gain")
class RankGain(BaseMethod):
    def wrap_model(self, model, args):
        for name, layer in list(model.named_modules()):
            parent, _, leaf = name.rpartition(".")
            if isinstance(layer, nn.Linear) and leaf in args.target_modules:
                if layer.bias is not None:
                    raise ValueError("Expected a bias-free projection")
                setattr(model.get_submodule(parent), leaf, GainFactors(layer, args))
        return model
```

The [factor layer](../utils/low_rank/factors.py) applies `lora_A`, the gain and then `lora_B`. The optimizer picks up the new parameter automatically. To reconstruct these layers on reload, make two changes in [`lrep/checkpoints.py`](../../lrep/checkpoints.py).

- In `options`, add `"rank_gain": ["rank", "lora_alpha", "train_scaling"],` to `names`.
- In `resolve_metadata`, add `"rank_gain"` to the tuple that accepts `target_modules`. The gain values are already part of the model’s state dictionary.

```bash
python train.py --corpus local --device cpu --method rank_gain \
  --rank 16 --target-modules q_proj v_proj --steps 2 --warmup-ratio 0 \
  --batch-size 2 --gradient-accumulation 1 --max-length 64 --out runs/rank-gain
python -m lrep.checkpoints runs/rank-gain
```

The checkpoint contains a 16-element gain vector in each query and value projection. The last command verifies the file hash, reloads the model and checks that a forward pass produces finite logits of the expected shape. If you change the shape of the factors, save and validate any additional dimensions in the same two functions.

### Weight updates

[ReLoRA](relora.py) keeps a dense weight and periodically merges a low-rank update into it. This variant trains the output factor B at twice the learning rate of A. It inherits the merge schedule and optimizer reset from `ReLoRAMethod.on_step_begin`, which calls `build_param_groups` again after each merge.

Create `para_eff_pt/methods/fast_b.py` and [register](#register-a-method) `fast_b`.

```python
from para_eff_pt.core.base_method import register_method
from para_eff_pt.methods.relora import ReLoRAMethod


@register_method("fast_b")
class FastB(ReLoRAMethod):
    def build_param_groups(self, model, args):
        base, output = [], []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                group = output if name.endswith(".lora_B.weight") else base
                group.append(parameter)
        groups = [{"params": base}]
        if output:
            groups.append({"params": output, "lr": 2 * args.lr})
        return groups
```

Include `fast_b` in the ReLoRA checks below. For each equality check, change `a.method == "relora"` to `a.method in ("relora", "fast_b")`. Use `not in` for inequality checks and keep the existing object prefix, including `self.a` where used.

| File | Changes |
| --- | --- |
| [`lrep/training.py`](../../lrep/training.py) | In `fit`, rebuild distributed training when the dense phase ends. |
| [`lrep/checkpoints.py`](../../lrep/checkpoints.py) | Copy the `"relora"` entry in `options` under `"fast_b"`. Include the new name in the `adapters_active` checks in `save` and `resolve_metadata` and in the `target_modules` tuple. |
| [`lrep/flops.py`](../../lrep/flops.py) | Extend the ReLoRA checks in `period`, `event` and `Meter` to record the dense phase, adapter phase and merge cost. |
| [`benchmarks/training.py`](../../benchmarks/training.py) | Extend both `!= "relora"` checks in `position_refresh` and `measure` so the benchmark times merges. |

```bash
python train.py --corpus local --device cpu --method fast_b \
  --rank 16 --target-modules q_proj v_proj --steps 4 --warmup-ratio 0 \
  --dense-steps 1 --merge-interval 2 --batch-size 1 --gradient-accumulation 1 \
  --max-length 64 --out runs/fast-b
python -m lrep.checkpoints runs/fast-b
```

The first update is dense. The adapters start on the second update and merge before the third. Check that `phases.adapter.merges` in `runs/fast-b/flops.json` is 1. If you change the merge rule in `on_step_begin`, update the event timing and cost in `lrep/flops.py` to match.

### Optimizer state

[GaLore](galore.py) tracks moments of projected gradients. This variant clips each projected entry to `[-0.1, 0.1]` before AdamW updates those moments. The original projection basis and the mapping back to the dense weights stay the same.

Create `para_eff_pt/methods/clipped_galore.py` and [register](#register-a-method) `clipped_galore`.

```python
from para_eff_pt.core.base_method import register_method
from para_eff_pt.methods.galore import GaLoreHandler, GaLoreMethod


class ClippedHandler(GaLoreHandler):
    def project(self, grad, state, group):
        projected = super().project(grad, state, group)
        return projected.clamp(-0.1, 0.1)


@register_method("clipped_galore")
class ClippedGaLore(GaLoreMethod):
    def get_gradient_handler(self, args):
        return ClippedHandler(use_nl=args.galore_use_nl)
```

Add `"clipped_galore"` to `PROJECTIONS` in [`lrep/flops.py`](../../lrep/flops.py) so FLOP counting and throughput measurement use the projection refresh interval. The [optimizer](../core/composable_optimizer.py) calls `project` on parameter groups with a rank and `apply_update` to map updates back. The saved weights remain dense.

```bash
python train.py --corpus local --device cpu --method clipped_galore \
  --rank 16 --target-modules q_proj v_proj --steps 2 --warmup-ratio 0 \
  --batch-size 2 --gradient-accumulation 1 --max-length 64 --out runs/clipped-galore
python -m lrep.checkpoints runs/clipped-galore
```

The first entry under `phases.training.samples` in `runs/clipped-galore/flops.json` should show a projection refresh.

### Compare your variant with the original

Use the same data, token budget and seed for both training runs. Compare validation perplexity in [`metrics.jsonl`](../../lrep/README.md#training-outputs). The [throughput benchmark](../../benchmarks/README.md#throughput) uses synthetic inputs. On a GPU, run the pair you implemented with matching settings.

```bash
for method in vanilla rank_gain; do
  python benchmark.py throughput --method "$method" --rank 16 \
    --target-modules q_proj v_proj --out "outputs/$method.json"
done
```

Replace `vanilla rank_gain` with `relora fast_b` or `galore clipped_galore` for the other examples. These tutorials use the standard forward path. [Structure-aware activation checkpointing](../../benchmarks/README.md#activation-checkpointing) and [V/O absorption](../../benchmarks/README.md#vo-absorption) currently support `vanilla`, `cola` and `loro`.

## Add an optimizer

Return a PyTorch optimizer from `build_optimizer` to keep the model and learning-rate schedule unchanged. For example, create `para_eff_pt/methods/sgd.py` with `--beta1` as the momentum coefficient.

```python
import torch

from para_eff_pt.core.base_method import BaseMethod, register_method


@register_method("sgd")
class SGDMethod(BaseMethod):
    def build_optimizer(self, param_groups, args):
        return torch.optim.SGD(
            param_groups,
            lr=args.lr,
            momentum=args.beta1,
            weight_decay=args.weight_decay,
        )
```

Import `sgd` in [`__init__.py`](__init__.py) and add `"sgd"` to `METHODS` in [`lrep/protocol.py`](../../lrep/protocol.py). The [local CPU example](../../lrep/README.md#custom-data) then works with `--method sgd`.

```bash
python train.py --corpus local --device cpu --method sgd --lr 0.01 --beta1 0.9 \
  --steps 2 --batch-size 2 --gradient-accumulation 1 --max-length 64 \
  --out runs/sgd-local
```
