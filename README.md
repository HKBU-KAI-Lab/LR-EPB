# LR-EPB

Training and measurement code for *When Is Low-Rank Pretraining Actually Efficient? A Resource-Aware Benchmark*.

[Install](#install) · [Prepare data](#prepare-data) · [Train](#train) · [Custom methods and datasets](#custom-methods-and-datasets) · [Measure efficiency](#measure-efficiency) · [Load and evaluate](#load-and-evaluate)

## Install

Run from the repository root on Linux with Python 3.11. GPU training uses BF16 and NCCL. For CPU training or tests, install the CPU build of PyTorch instead of the CUDA build.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Prepare data

[Download and prepare the data](DATA.md) with the Hugging Face CLI, then check a validation batch on CPU.

Place the [T5-base tokenizer](https://huggingface.co/google-t5/t5-base/tree/a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1) files (`config.json`, `spiece.model` and `tokenizer.json`) in `data/tokenizer/`. Use `--tokenizer` and `--data` to point to other local directories.

| `--corpus` | Default `--data` | Files relative to the data directory |
| --- | --- | --- |
| `fineweb` | `data/fineweb` | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb_edu_100BT-shuffled/tree/be6b2a50d3a9c60d330c45384e80c7863cd3a25d/data) uses `data/train-00000-of-00100.parquet` through shard `00098` for training. Shard `00099` is held out before shuffling. |
| `c4` | `data/c4` | [C4 English](https://huggingface.co/datasets/allenai/c4/tree/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en) uses `en/c4-train.00000-of-01024.json.gz` through shard `00079` and all eight `en/c4-validation.*.json.gz` files. |
| `local` | `data/local` | Provide separate `train.parquet` and `validation.parquet` files with a nonempty `text` column. Keep the splits disjoint. |

## Train

After preparing FineWeb-Edu and the tokenizer, run the default 60M Full-size model on one GPU.

```bash
python train.py
```

Choose a new `--out` directory for each run. The default is `runs/train`. All sizes and methods share the starting values below. To reproduce a specific experiment, pass its settings explicitly.

| Option | Default |
| --- | --- |
| `--lr`, `--beta1`, `--beta2`, `--eps` | 0.003, 0.9, 0.95, 1e-6 |
| `--weight-decay`, `--grad-clipping` | Both disabled |
| `--rank` | 128 for projection and factorization methods |
| `--batch-size`, `--total-batch-size`, `--max-length` | 8 sequences per device, 512 globally, up to 256 positions per sequence |
| `--steps` | 10,000 updates |
| `--target-pflops` with `--budget flops` | 1,000 cumulative PFLOPs |
| `--profile-updates` | First 500 updates per training phase |

If you specify `--gradient-accumulation` and omit `--total-batch-size`, the global batch is the product of process count, per-device batch size and accumulation steps.

For multi-GPU training, `torchrun` sets the process count. This example uses four GPUs, 16 sequences per GPU and eight microbatches per update.

```bash
torchrun --standalone --nproc_per_node=4 train.py \
  --size 350m --method galore --rank 128 \
  --lr 0.01 --beta1 0.9 --beta2 0.95 \
  --projection-scale 0.25 --update-proj-gap 200 \
  --batch-size 16 --gradient-accumulation 8 \
  --steps 10000 --out runs/galore-steps
```

To stop on cumulative compute, replace `--steps` with `--target-pflops`. One PFLOP is 10¹⁵ floating-point operations.

```bash
torchrun --standalone --nproc_per_node=4 train.py \
  --size 350m --method galore --rank 128 \
  --batch-size 16 --gradient-accumulation 8 \
  --lr 0.01 --beta1 0.9 --beta2 0.95 \
  --projection-scale 0.25 --update-proj-gap 200 \
  --target-pflops 3000 --out runs/galore-compute

python compare_ppl.py runs/galore-steps runs/galore-compute
```

The trainer stops at the requested budget or the last complete global batch in a single pass. Check `metrics.jsonl` for actual steps, input positions, validation perplexity and estimated cumulative FLOPs. The comparison script reads the two measured endpoints and reports whether each target was reached.

## Custom methods and datasets

### Train on your own data

Use `--corpus local` with any directory containing `train.parquet` and `validation.parquet`. Each row should have a nonempty string in the `text` column. The trainer tokenizes each row separately with T5-base. Split your documents before conversion so that no document appears in both files.

If you have `train.txt` and `validation.txt` with one example per line, run this Python snippet from the repository root. Skip it if your data is already in Parquet format.

```python
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

root = Path("data/local")
root.mkdir(parents=True, exist_ok=False)
for split in ("train", "validation"):
    with open(f"{split}.txt", encoding="utf-8") as src:
        rows = [line.strip() for line in src if line.strip()]
    pq.write_table(pa.table({"text": rows}), root / f"{split}.parquet")
```

This two-step CPU example needs at least four training rows, one validation row and the tokenizer in `data/tokenizer/`. Set `--data` to the directory containing both files.

```bash
python train.py --corpus local --data data/local --device cpu \
  --method cola --rank 16 --steps 2 --warmup-ratio 0 \
  --batch-size 2 --gradient-accumulation 1 --max-length 64 \
  --out runs/cola-local
```

To evaluate the saved model on the same split, run the following command.

```bash
python evaluate.py runs/cola-local/lrep-local-60m-cola-matched-tokens \
  --tokenizer data/tokenizer --data data/local --device cpu
```

### Add a training method

To tune a built-in method, pass its options directly to `train.py`. For example, `python train.py --method galore --rank 64 --lr 0.005 --show` previews the resolved settings.

Training and individual throughput and memory tests share optimizer options. The table lists common choices. Use `--target-modules q_proj v_proj` to restrict a projection or factorization to those layers.

| Method | Example options |
| --- | --- |
| Full-size | `--cycle-length`, `--restart-warmup-steps` (training schedule) |
| SinkGD | `--sinkhorn-iters`, `--sink-lr-scale`, `--sinkgd-eps` |
| GaLore, GoLore, Fira, APOLLO | `--rank`, `--proj-type`, `--projection-scale`, `--update-proj-gap` |
| APOLLO | `--apollo-proj`, `--apollo-scale-type`, `--apollo-scale-front` |
| Alice | `--rank`, `--alice-update-interval`, `--alice-leading-basis`, `--alice-beta3`, `--alice-alpha-scale`, `--alice-alpha-c`, `--alice-gamma`, `--alice-comp-beta`, `--alice-adam-beta2` |
| ReLoRA | `--merge-interval`, `--lora-alpha`, `--dense-steps` (training warm start) |
| Vanilla LR, LORO | `--init-type`, `--lora-alpha`, `--lora-dropout`, plus `--exact-interval` for LORO |
| SLTrain | `--sparse-ratio`, `--random-subspace`, `--train-scaling` |
| CoLA | `--cola-lr-act`, `--cola-only-lr-act` |

For a new optimizer, create `para_eff_pt/methods/sgd.py`. This example uses `--beta1` as the momentum coefficient and keeps the existing model and learning-rate schedule.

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

Add `sgd,` to the import list in [the methods package](para_eff_pt/methods/__init__.py) and `"sgd",` to the `METHODS` tuple in [lrep/protocol.py](lrep/protocol.py).

Run the CPU example above with `--method sgd --lr 0.01 --beta1 0.9` in place of `--method cola --rank 16` and a fresh `--out runs/sgd-local`. Use `python benchmark.py throughput --method sgd --lr 0.01 --show` to preview an individual benchmark.

For methods that change the model, override `wrap_model` in your [BaseMethod](para_eff_pt/core/base_method.py) subclass. Add new arguments in [lrep/options.py](lrep/options.py) and record any settings needed to rebuild the model in `options` and `resolve_metadata` in [lrep/checkpoints.py](lrep/checkpoints.py).

## Measure efficiency

Training profiles use real data and optimizer updates. The standalone GPU benchmarks use generated token IDs, independent of the training data.

```bash
python train.py --method galore --rank 64 --profile-only --out profiles/galore
python summarize_flops.py profiles > costs.csv

python benchmark.py throughput --size 350m --method fira --rank 128 \
  --batch 8 --accumulation 4 --length 512 --out outputs/fira.json
python benchmark.py memory --size 350m --method cola --checkpoint ac \
  --batch 8 --length 512 --out outputs/cola-memory.json
python benchmark.py serve --size 350m --method loro --batch 4 \
  --path absorbed --out outputs/loro-serving.json
python benchmark.py decode --size 350m --method loro --batch 4 \
  --path direct --out outputs/loro-decode.json
```

Each `benchmark.py` command measures one configuration and saves one JSON file. For `throughput` and `memory`, use `--accumulation 1` to time a single microbatch per update or add `--short-window` for shorter timing blocks. For `serve` and `decode`, pass `--weights MODEL_DIR` to load a local checkpoint.

## Load and evaluate

The default training run saves its final model under `runs/train/`. For a separate model bundle, set `MODEL` to the directory containing `checkpoint.json` and `model.safetensors`.

```bash
MODEL=runs/train/lrep-60m-full-matched-tokens
python -m lrep.checkpoints "$MODEL" --verify-only
python evaluate.py "$MODEL" --tokenizer data/tokenizer --data data/fineweb --device cuda
python generate.py "$MODEL" --tokenizer data/tokenizer --device cuda \
  --text "The surface of the Moon" --tokens 32
```

For Python inference, import `load_checkpoint` from `lrep.checkpoints`. Model snapshots contain inference tensors. They omit optimizer state and the training data cursor.

For `--task downstream --data data/downstream`, place the following files under `data/downstream/`.

- [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) at `ai2_arc/ARC-Challenge/test-00000-of-00001.parquet`
- [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) at `hellaswag/data/validation-00000-of-00001.parquet`
- [LAMBADA](https://huggingface.co/datasets/EleutherAI/lambada_openai) at `lambada_openai/default/test/default.parquet`

## Tests and credits

Run `python -m unittest discover -s tests -v` on CPU. The tests exercise optimizer updates, distributed training, FLOP accounting, input partitions and model serialization with small fixtures. See [implementation credits and third-party notices](NOTICE.md).

### Acknowledgement

We thank Athanasios Glentis and coauthors for sharing [Memory Efficient Pretraining](https://github.com/OptimAI-Lab/Memory_Efficient_Pretraining), the codebase on which we built the LR-EPB training framework.

We also thank the [CoLA](https://github.com/alvin-zyl/CoLA/tree/d2999e9b435c1bff9a1fb1dfdf820ac0b958cd1e/cola) authors for the CoLA-M activation checkpointing code and the [LORO](https://github.com/mzf666/LORO-main/blob/4da57b6a58217906f1750f0c8e5e892df66e260d/loro_torch/loro_optim.py) authors for the paired low-rank update.
