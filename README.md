# LR-EPB · Low-Rank Pretraining in PyTorch

[*When Is Low-Rank Pretraining Actually Efficient? A Resource-Aware Benchmark*](https://openreview.net/forum?id=MFyJvvmUr8)

**LR-EPB** is an open-source PyTorch framework for developing and benchmarking low-rank pretraining methods. It compares validation perplexity at matched token or FLOP budgets and measures both **training efficiency** and **inference efficiency**.

LR-EPB includes **10 low-rank methods** and **2 baselines** for Llama models with 60M, 130M, 350M or 1B parameters. You can [extend a built-in method or add your own](#add-your-own-method) and train on FineWeb-Edu, C4 or [your own data](#train-on-your-own-data).

## 📖 Table of Contents

- [Quick Start](#quick-start)
- [Methods](#methods)
- [Results](#results)
- [Add your own method](#add-your-own-method)
- [Train on your own data](#train-on-your-own-data)
- [Tests and evaluation](#tests-and-evaluation)
- [Citation](#citation)
- [Acknowledgement](#acknowledgement)

## Quick Start

```bash
git clone https://github.com/HKBU-KAI-Lab/LR-EPB.git
cd LR-EPB
conda create -n lr-epb python=3.11 pip -y
conda activate lr-epb
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Train a 60M Llama model with GaLore on FineWeb-Edu using one GPU.

```bash
python download_data.py --corpus fineweb
python train.py --corpus fineweb --method galore --size 60m --lr 0.01 --out runs/galore
```

For [C4 English](lrep/README.md#datasets), use `--corpus c4` in both commands.

## Methods

We group the ten methods by where they use low rank.

- **Model weights** — Vanilla LR, [SLTrain](https://github.com/andyjm3/SLTrain), [CoLA](https://github.com/alvin-zyl/CoLA), [LORO](https://github.com/mzf666/LORO-main)
- **Weight updates** — [ReLoRA](https://github.com/Guitaricet/relora)
- **Optimizer state** — [GaLore](https://github.com/jiaweizzhao/GaLore), [GoLore](https://github.com/pkumelon/Golore), [Fira](https://github.com/xichen-fy/Fira), [Alice](https://arxiv.org/abs/2502.07752), [APOLLO](https://github.com/zhuhanqing/APOLLO)

**Baselines** — Full-size (AdamW), [SinkGD](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3d6235707dbc91acda049a0ccd641a7e-Abstract-Conference.html)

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

## Results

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

Our model checkpoints are available at [LR-EPB checkpoints](https://drive.google.com/drive/folders/1qbl6HWhLRpda7W-bG5m7HIxb61qhNjkC).

## Add your own method

The [method guide](para_eff_pt/methods/README.md#add-your-own-method) uses Vanilla LR, ReLoRA and GaLore to show how to implement and benchmark a new method.

## Train on your own data

Follow the [custom data guide](lrep/README.md#custom-data) to prepare your training and validation sets and run a small experiment.

## Tests and evaluation

The [evaluation guide](benchmarks/README.md) covers validation perplexity, zero-shot accuracy and the cost of training and inference.

- **Training efficiency** — We measure training FLOPs, throughput and peak GPU memory.
- **Inference efficiency** — We measure time to first token and study how [V/O absorption](benchmarks/README.md#vo-absorption) affects decoding latency, KV cache size and peak memory during generation.

## Citation

If you find LR-EPB useful for your research, please cite our ICLR 2027 paper.

```bibtex
@inproceedings{yuan2027when,
  title     = {When Is Low-Rank Pretraining Actually Efficient? A Resource-Aware Benchmark},
  author    = {Yuan, Yifei and Mo, Zhanfeng and Zhao, Kangfei and Huang, Long-Kai},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=MFyJvvmUr8}
}
```

## Acknowledgement

Thanks to [CoLA](https://github.com/alvin-zyl/CoLA) for the CoLA-M activation checkpointing code.
