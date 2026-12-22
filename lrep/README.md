# Data and training

[LR-EPB](../README.md) · [Install](#install) · [Datasets](#datasets) · [Training budgets](#training-budgets) · [Outputs](#training-outputs) · [Custom data](#custom-data) · [Tests and evaluation](../benchmarks/README.md)

Run the commands from the repository root. Use [`train.py`](../train.py) for a single process or launch it with [`torchrun`](#compare-token-and-flop-budgets) for distributed training. Both accept the same model, method and data options.

## Install

Use Python 3.11 on Linux. GPU training uses NCCL and defaults to BF16.

```bash
conda create -n lr-epb python=3.11 pip -y
conda activate lr-epb
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

If you already have a compatible PyTorch 2.8.0 installation, install the remaining dependencies with the last command. For the [CPU example](#custom-data), replace `cu128` with `cpu` in the PyTorch install command.

## Datasets

Choose **one** download based on the sizes below. [download_data.py](../download_data.py) fetches the [T5-base tokenizer](https://huggingface.co/google-t5/t5-base) for every corpus. For FineWeb-Edu and C4, it also downloads the shards listed below.

```bash
python download_data.py --corpus fineweb
python download_data.py --corpus c4
python download_data.py --corpus local
```

| Corpus | Download | Training | Validation |
| --- | --- | --- | --- |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb_edu_100BT-shuffled) | ~303 GB | Shards 00000–00098 | Shard 00099 |
| [C4 English](https://huggingface.co/datasets/allenai/c4) | ~26 GB | First 80 training shards | All 8 validation shards |
| [Local](#custom-data) | Tokenizer only | `train.parquet` | `validation.parquet` |

Use the same `--corpus` in [train.py](../train.py). The default paths are `data/<corpus>/` and `data/tokenizer/`. For FineWeb-Edu and C4, pass matching `--data` and `--tokenizer` paths to both scripts. For local data, the download script only needs the tokenizer path.

The [loader](data.py) separates the splits before shuffling, streams the `text` column and tokenizes each row independently. Training pads or truncates to `--max-length`. Validation uses 256 positions per row and stops at the first complete row that brings the count to at least 10 million non-padding tokens. A smaller local validation set uses all its rows. Perplexity excludes padding and the first token of each row.

## Training budgets

For each comparison, use the same validation split and tokenizer. Set one stopping rule for each run.

| Question | Stopping rule | What to keep fixed |
| --- | --- | --- |
| How well does each method learn from the same data? | `--steps N` selects a token budget. | Update count, global batch size, sequence length, data order and validation split |
| How well does each method use the same compute? | `--target-pflops F` selects a FLOP budget. | Total training FLOPs and validation split. The number of updates can change. |

The default configuration is a 60M Llama model with full-rank AdamW on FineWeb-Edu. You can change `--size` to `60m`, `130m`, `350m` or `1b`. The defaults below apply at all sizes. Choose a fresh `--out` directory for each run.

| Option | Command-line default |
| --- | --- |
| `--lr`, `--beta1`, `--beta2`, `--eps` | 0.003, 0.9, 0.95, 1e-6 |
| `--weight-decay`, `--grad-clipping` | Both disabled |
| `--rank` | 128 for projection and factorization methods |
| `--batch-size`, `--total-batch-size`, `--max-length` | 8 sequences per device, 512 globally, 256 positions per sequence |
| `--steps` | 10,000 updates in token mode |
| `--target-pflops` | 1,000 PFLOPs with `--budget flops` |
| `--profile-updates` | First 500 updates per training phase |


### Compare token and FLOP budgets

The two runs below use the 350M GaLore settings from Appendix A and Tables 3–4 of the [paper](https://openreview.net/forum?id=MFyJvvmUr8). For a fixed token budget, set `--steps` and keep the global batch size and sequence length constant. Four GPUs × 32 sequences × four accumulation steps give 512 sequences per update. Each update counts 131,072 token positions, including padding.

```bash
torchrun --standalone --nproc_per_node=4 train.py \
  --size 350m --method galore --rank 256 \
  --lr 0.01 --beta1 0.9 --beta2 0.95 \
  --projection-scale 0.25 --update-proj-gap 200 \
  --batch-size 32 --gradient-accumulation 4 --max-length 256 \
  --steps 60000 --out runs/galore-steps
```

For the matched-FLOPs run, set `--target-pflops` to the 350M Full-size budget of 16,408.1 PFLOPs. To match a different reference run, divide its final `total_flops` in `flops.json` by 10¹⁵.

```bash
torchrun --standalone --nproc_per_node=4 train.py \
  --size 350m --method galore --rank 256 \
  --lr 0.01 --beta1 0.9 --beta2 0.95 \
  --projection-scale 0.25 --update-proj-gap 200 \
  --batch-size 32 --gradient-accumulation 4 --max-length 256 \
  --target-pflops 16408.1 --out runs/galore-compute

python compare_ppl.py runs/galore-steps runs/galore-compute
```

Training ends at the budget or the last complete global batch in one pass. [compare_ppl.py](../compare_ppl.py) compares two budgets for the same method, model size, rank and validation set. Pass the token run directory first and the FLOP run second. It reports perplexity, updates, FLOPs and whether each run reached its target.

## Training outputs

The [60M GaLore example](../README.md#quick-start) writes the following files under `runs/galore/`.

| Path | Contents |
| --- | --- |
| `recipe.json` | Training configuration for this run |
| `metrics.jsonl` | Validation perplexity, completed updates and token counts |
| `flops.json` | [FLOP estimates](../benchmarks/README.md#training-flops) and sampled updates |
| `lrep-60m-galore-matched-tokens/` | Final [checkpoint](../benchmarks/README.md#checkpoints) with `model.safetensors` and `checkpoint.json` |

Use `--save-every N` to keep intermediate checkpoints under `snapshots/`.

## Custom data

Run `python download_data.py --corpus local` for the tokenizer. Prepare two disjoint Parquet files with a nonempty `text` string per row. To convert plain text, put one document per line in `data/raw/train.txt` and `data/raw/validation.txt`. Git ignores the `data/` directory.

```python
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

root = Path("data/local")
root.mkdir(parents=True, exist_ok=False)
for split in ("train", "validation"):
    with (Path("data/raw") / f"{split}.txt").open(encoding="utf-8") as src:
        rows = [line.strip() for line in src if line.strip()]
    pq.write_table(pa.table({"text": rows}), root / f"{split}.parquet")
```

This two-update CPU run needs at least four training rows and one validation row.

```bash
python train.py --corpus local --data data/local --device cpu \
  --method cola --rank 16 --steps 2 --warmup-ratio 0 \
  --batch-size 2 --gradient-accumulation 1 --max-length 64 \
  --out runs/cola-local
```

The checkpoint is in `runs/cola-local/lrep-local-60m-cola-matched-tokens/`. See [Load and evaluate a checkpoint](../benchmarks/README.md#checkpoints) for the CPU evaluation command.
