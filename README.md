# LR-EPB · A Framework for Low-Rank Efficient Pretraining

**LR-EPB** is an open-source PyTorch framework for developing and benchmarking low-rank pretraining methods. It uses the evaluation protocol from our ICLR 2027 paper [*(When Is Low-Rank Pretraining Actually Efficient? A Resource-Aware Benchmark)*](https://openreview.net/forum?id=MFyJvvmUr8)
to compare validation perplexity at **matched token** or **matched FLOP** budgets and measure both **training efficiency** and **inference efficiency**.

LR-EPB includes **10 low-rank methods** and **2 reference baselines** for Llama models with 60M, 130M, 350M or 1B parameters. You can [extend a built-in method or add your own](#add-your-own-method) and train on FineWeb-Edu, C4 or [your own data](#train-on-your-own-data).

## 📖 Table of Contents

- [Quick Start](#quick-start)
- [Methods](#methods)
- [Evaluation and Benchmarking](#benchmarking)
- [Results](#results)
- [Checkpoints](https://drive.google.com/drive/folders/1qbl6HWhLRpda7W-bG5m7HIxb61qhNjkC)
- [Add your own method](#add-your-own-method)
- [Citation](#citation)

## Quick Start

### Install

GPU training uses Linux and defaults to BF16. See the [installation guide](lrep/README.md#install) for CPU setup.

```bash
git clone https://github.com/HKBU-KAI-Lab/LR-EPB.git
cd LR-EPB
conda create -n lr-epb python=3.11 pip -y
conda activate lr-epb
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### Train a model

Run [`train.py`](train.py) from the repository root. All methods use the same command format.

```text
python train.py --method METHOD --size SIZE --corpus CORPUS --out DIR
                [--rank R] [--lr LR] [--steps N | --target-pflops F] [--show]
```

Choose a [method](#methods), a model size (`60m`, `130m`, `350m`, `1b`) and a [corpus](lrep/README.md#datasets) (`fineweb`, `c4`, `local`). Use a new output directory for each run. Append `--show` to preview the settings without data or a GPU.

**Example.** Train a 60M Llama model with GaLore on FineWeb-Edu using one GPU. The initial download is about 303 GB.

```bash
python download_data.py --corpus fineweb
python train.py --method galore --size 60m --corpus fineweb \
  --rank 128 --lr 0.01 --steps 10000 --out runs/galore
```

Read validation perplexity from `runs/galore/metrics.jsonl`. The [run directory](lrep/README.md#training-outputs) also contains the training configuration, FLOP estimates and final checkpoint.

### Train on your own data

Use `--corpus local --data DIR` with `train.parquet` and `validation.parquet` in `DIR`. Each file needs a `text` column. See the [custom data guide](lrep/README.md#custom-data) for tokenizer setup and file preparation.

## Methods

We implemented **10 existing low-rank pretraining methods** in LR-EPB using a common data pipeline, trainer and evaluation protocol. The [three method families](para_eff_pt/methods/README.md#where-low-rank-enters) differ in which tensors they compress and how that affects memory and computation.

| Low-rank component | Implementations | Effect on training |
| --- | --- | --- |
| Model weights | [Vanilla LR](para_eff_pt/methods/lorafa.py), [SLTrain](para_eff_pt/methods/sltrain.py), [CoLA](para_eff_pt/methods/cola.py), [LORO](para_eff_pt/methods/loro.py) | Factorization reduces storage for weights, gradients and optimizer states. Fully factorized layers can also reduce FLOPs per token. |
| Weight updates | [ReLoRA](para_eff_pt/methods/relora.py) | Low-rank updates reduce gradient and optimizer storage during adapter training. The base weights stay dense. |
| Optimizer states | [GaLore](para_eff_pt/methods/galore.py), [GoLore](para_eff_pt/methods/golore.py), [Fira](para_eff_pt/methods/fira.py), [Alice](para_eff_pt/methods/alice.py), [APOLLO](para_eff_pt/methods/apollo.py) | The optimizer stores statistics in a smaller subspace. Weights and gradients stay dense. |

The two reference baselines are [full-rank AdamW](para_eff_pt/methods/full_rank.py) and [SinkGD](para_eff_pt/methods/sinkgd.py).

To [switch methods](para_eff_pt/methods/README.md#switch-methods), pass the lowercase name to `--method`. Use `vanilla` for Vanilla LR and `full` for AdamW. Omit `--rank` for both baselines.

## Useful Result Summary from [our ICLR paper](https://openreview.net/forum?id=MFyJvvmUr8)

### Summary of low-rank pretraining methods

| Where low rank enters | Weights | Gradients | Optimizer state | Activations | FLOPs/token | Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Model weights | ↓ | ↓ | ↓ | =ᵃ | ↓ᵇ | Factorized |
| Weight updates | ≈ | ↓ | ↓ | = | ≈ | Dense |
| Optimizer state | = | = | ↓ | = | ≈ | Dense |
| Full-size (baseline) | = | = | = | = | = | Dense |
| SinkGD (baseline) | = | = | ∅ | = | ≈ | Dense |

Relative to Full-size · ↓ Reduced · = Unchanged · ≈ Small overhead · ∅ No optimizer state for the target matrices

ᵃ We extend CoLA-M’s [structure-aware activation checkpointing](benchmarks/README.md#activation-checkpointing) to Vanilla LR and LORO, reducing activation memory across all three fully factorized methods in LR-EPB.<br>
ᵇ SLTrain increases FLOPs per token.

### Perplexity comparison

**Table 2.** Validation perplexity on FineWeb-Edu at matched token counts and matched training FLOPs. **Bold** marks the lowest value in each column.

| Method | 60M<br>Tokens | 60M<br>FLOPs | 130M<br>Tokens | 130M<br>FLOPs | 350M<br>Tokens | 350M<br>FLOPs | 1B<br>Tokens | 1B<br>FLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-size | **21.70** | **21.70** | **16.97** | 16.97 | 13.15 | 13.15 | 11.66 | 11.66 |
| SinkGD | 22.62 | 22.95 | 17.14 | 16.80 | **12.54** | **12.62** | **10.08** | **10.08**‡ |
| GaLore | 26.90 | 27.08 | 18.56 | 18.32 | 14.72 | 14.95 | 11.94 | 11.84 |
| GoLore | 25.57 | 25.42 | 18.63 | 18.21 | 15.05 | 15.53 | — | — |
| Fira | 22.03 | 22.63 | 16.98 | **16.64** | 12.72 | 12.98 | 11.27 | 12.12 |
| Alice | 23.66 | 24.05 | 17.53 | 17.41 | 12.98 | 13.11 | 11.14 | — |
| APOLLO | 23.44 | 23.66 | 17.57 | 17.16 | 12.96 | 13.03 | 11.59 | — |
| ReLoRA | 24.46 | 24.52 | 19.58 | 19.44 | 15.96 | 16.08 | — | — |
| Vanilla LR | 31.09 | 29.18 | 22.42 | 21.81 | 21.02 | 17.99 | 16.33 | 16.23 |
| SLTrain | 24.40 | 30.17 | 19.62 | 19.75 | 15.26 | 18.69 | — | — |
| CoLA | 25.81 | 24.17 | 18.88 | 17.46 | 14.63 | 13.71 | 11.69 | 11.51 |
| LORO | 24.50 | 24.56 | 22.81 | 18.09 | 17.03 | 13.71 | 11.54 | 10.33 |

A dash indicates an unreported result. ‡ The 1B SinkGD run came within 0.1% of the FLOP budget, so both columns use the same run.

Compressing optimizer states had little effect on peak memory when activations dominated. Throughput gains from weight factorization grew with model size in our measurements. At inference, [V/O absorption](benchmarks/README.md#vo-absorption) reduced the value cache and sped up decoding at large batch sizes.

[Download checkpoints](https://drive.google.com/drive/folders/1qbl6HWhLRpda7W-bG5m7HIxb61qhNjkC) · [Reproduce the budget comparison](lrep/README.md#compare-token-and-flop-budgets) · [Run the tests](benchmarks/README.md#tests)

## Add your own method

To implement a new low-rank pretraining method, extend [`BaseMethod`](para_eff_pt/core/base_method.py) or one of the implementations above. You can change how the model represents weights, projects gradients or applies updates while reusing the training loop and evaluation tools.

Once you [register your method](para_eff_pt/methods/README.md#register-a-method), you can select it with `--method` in both `train.py` and `benchmark.py`. The [implementation guide](para_eff_pt/methods/README.md#add-your-own-method) covers all three method families, checkpoint loading and [comparison with a baseline](para_eff_pt/methods/README.md#compare-your-variant-with-the-original).

## Benchmarking

Choose a [training budget](lrep/README.md#training-budgets) based on what you want to hold fixed across methods.

- **To match tokens**, keep `--steps`, global batch size and sequence length fixed. Each method sees the same number of token positions.
- **To match FLOPs**, set `--target-pflops` to the same value for each method. The number of updates can vary with the cost per update.

[`evaluate.py`](benchmarks/README.md#checkpoints) measures validation perplexity and zero-shot accuracy. [`benchmark.py`](benchmarks/README.md) measures training throughput, peak GPU memory, and inference costs including time to first token, decoding latency and KV cache size.

## Citation

If you find LR-EPB useful for your research, please cite [our ICLR paper](https://openreview.net/forum?id=MFyJvvmUr8).

```bibtex
@inproceedings{yuan2027when,
  title     = {When Is Low-Rank Pretraining Actually Efficient? A Resource-Aware Benchmark},
  author    = {Yuan, Yifei and Mo, Zhanfeng and Zhao, Kangfei and Huang, Long-Kai},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=MFyJvvmUr8}
}
```

## Acknowledgments

We thank the authors of the [original implementations](NOTICE.md) for sharing their code.

