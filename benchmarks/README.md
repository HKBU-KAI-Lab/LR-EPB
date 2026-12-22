# Testing and evaluation

[LR-EPB](../README.md) · [Checkpoints](#checkpoints) · [Zero-shot evaluation](#zero-shot-evaluation) · [Efficiency](#efficiency) · [Tests](#tests)

Run commands from the repository root after [installation](../lrep/README.md#install). Choose the tool based on the quantity you want to measure.

| Measurement | Command | Inputs |
| --- | --- | --- |
| [Validation perplexity](#checkpoints) and [zero-shot accuracy](#zero-shot-evaluation) | `evaluate.py` | Checkpoint, tokenizer and evaluation data |
| [Training FLOPs](#training-flops) | `train.py --profile-only` | Training data, tokenizer and training configuration |
| [Throughput](#throughput) and [GPU memory](#memory) | `benchmark.py throughput` or `memory` | Model, method and workload settings |
| [Generation latency and KV cache size](#inference) | `benchmark.py serve` or `decode` | Model and workload settings, optional checkpoint |

For quality comparisons, use [matched token or FLOP budgets](../lrep/README.md#training-budgets). For speed and memory comparisons, hold the hardware, model size, attention backend and workload fixed across methods.


## Checkpoints

Set `MODEL` to the directory containing `checkpoint.json` and `model.safetensors`. These commands verify the [60M GaLore checkpoint](../README.md#quick-start), measure validation perplexity on FineWeb-Edu and generate text. For C4 or local checkpoints, point `evaluate.py --data` to the [corpus directory](../lrep/README.md#datasets) matching the checkpoint.

```bash
MODEL=runs/galore/lrep-60m-galore-matched-tokens
python -m lrep.checkpoints "$MODEL" --verify-only
python evaluate.py "$MODEL" --tokenizer data/tokenizer --data data/fineweb --device cuda
python generate.py "$MODEL" --tokenizer data/tokenizer --device cuda \
  --text "The surface of the Moon" --tokens 32
```

The [Python loader](../lrep/checkpoints.py) verifies the weight hash and rebuilds the model from `checkpoint.json`. It defaults to FP32 on the CPU in evaluation mode.

```python
from lrep.checkpoints import load_checkpoint

model = load_checkpoint("runs/galore/lrep-60m-galore-matched-tokens")
```

For the [local CPU example](../lrep/README.md#custom-data), evaluate on the validation rows in `data/local/`.

```bash
python evaluate.py runs/cola-local/lrep-local-60m-cola-matched-tokens \
  --tokenizer data/tokenizer --data data/local --device cpu
```

### Zero-shot evaluation

Place these files under `data/downstream/`. [evaluate.py](../evaluate.py) reports accuracy and standard error for each task.

| Task | Relative path |
| --- | --- |
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | `ai2_arc/ARC-Challenge/test-00000-of-00001.parquet` |
| [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) | `hellaswag/data/validation-00000-of-00001.parquet` |
| [LAMBADA](https://huggingface.co/datasets/EleutherAI/lambada_openai) | `lambada_openai/default/test/default.parquet` |

```bash
python evaluate.py "$MODEL" --task downstream --data data/downstream \
  --tokenizer data/tokenizer --device cuda
```

## Efficiency

[Training FLOPs](#training-flops) · [Throughput](#throughput) · [Activation checkpointing](#activation-checkpointing) · [V/O absorption](#vo-absorption)

The FLOP profiler uses training data. The single-GPU benchmarks use generated token IDs and write one JSON file per command. Choose a new output path for each measurement.

### Training FLOPs

Profile GaLore on [FineWeb-Edu](../lrep/README.md#datasets) and collect the per-phase costs in a CSV.

```bash
python train.py --size 60m --method galore --rank 128 --lr 0.01 --profile-only \
  --profile-updates 500 --out profiles/galore
python summarize_flops.py profiles > costs.csv
```

The [FLOP counter](../lrep/flops.py) uses PyTorch’s `FlopCounterMode` for the first 500 updates of each training phase by default. It counts forward and backward passes, gradient clipping when enabled, optimizer updates and periodic operations in the sample across all ranks. Additional formulas cover SVD, QR and linear solves. The counter adds corrections for missing operations.

In the example above, `total_flops` in `profiles/galore/flops.json` covers the 500 sampled updates. During a [full training run](../lrep/README.md#compare-token-and-flop-budgets), each subsequent update adds the sample mean for its phase to the cumulative budget.

ReLoRA profiles the dense and adapter phases separately and adds the cost of each merge. Use `--merge-interval 2000` and set `--dense-steps` to 2,000 at 60M, 4,000 at 130M or 10,000 at 350M. Choose a step budget that includes the adapter samples. For example, use `--steps 60000 --dense-steps 10000` at 350M.

### Throughput

Measure 350M Fira on a single GPU with math SDPA. Each update processes 32 × 4 × 256 = 32,768 token positions.

```bash
python benchmark.py throughput --size 350m --method fira --rank 256 --lr 0.01 \
  --batch 32 --accumulation 4 --length 256 --backend math --out outputs/fira.json
```

The [timer](training.py) covers gradient accumulation, the optimizer step and gradient clipping when enabled. For this example it runs 25 warmup updates and times 125 regular updates. It measures the extra time for a projection refresh and the following update together, then spreads that cost over the refresh interval. For shorter periods that fit in the timing window, it times complete cycles.

Read `tokens_per_second` and `mean_seconds` for throughput and update time. Use `--short-window` for shorter timing blocks or `--accumulation 1` for one microbatch per update.

### Activation checkpointing

Hold the model, rank, batch size and sequence length fixed. Change only `--checkpoint` to measure how recomputation affects memory and step time.

```bash
for mode in base gcp ac; do
  python benchmark.py memory --size 350m --method cola --rank 256 --lr 0.003 \
    --batch 32 --accumulation 4 --length 256 --backend math --checkpoint "$mode" \
    --out "outputs/cola-$mode.json"
done
```

| Mode | Activation checkpointing strategy |
| --- | --- |
| `base` | Standard forward and backward passes without activation checkpointing. |
| `gcp` | Recomputes each [Transformer layer](../para_eff_pt/peft_pretraining/modeling_llama.py). |
| `ac` | Places [checkpoint boundaries at the low-rank projections](../para_eff_pt/utils/strict_structure_ac.py) and recomputes the operations between them. |

Both `memory` and `throughput` accept these modes. Use `ac` with `vanilla`, `cola` or `loro`, all seven projections, fixed scaling and zero dropout.

Compare `peak_reserved_gib` and `mean_seconds` across runs. Peak reserved memory includes unused blocks held by PyTorch’s caching allocator. The separate `peak_allocated_gib` field measures memory occupied by tensors. For the component breakdown, use `--batch 32 --accumulation 1` and read `components_bytes`. Components can peak at different times, so their sum can differ from the overall peak. For SinkGD, the token embeddings, RMSNorm parameters and output head still use AdamW and contribute to optimizer memory.

### V/O absorption

Direct inference stores full-width values in the KV cache. [V/O absorption](serve.py) precomputes a product of the value and output projection factors for each attention head. It caches low-rank values and applies the product during decoding. You can switch paths on the same Vanilla LR, CoLA or LORO model without retraining.

```bash
for path in direct absorbed; do
  python benchmark.py serve --size 350m --method loro --rank 256 \
    --batch 64 --path "$path" --out "outputs/loro-serve-$path.json"
  python benchmark.py decode --size 350m --method loro --rank 256 \
    --batch 64 --path "$path" --out "outputs/loro-decode-$path.json"
done
```

These commands use identical initial weights and token IDs for both paths. Both preallocate the BF16 KV cache. To test trained weights, set `FACTOR_MODEL` to a Vanilla LR, CoLA or LORO checkpoint directory with factorized `v_proj` and `o_proj` layers. Replace `--rank 256` with `--weights "$FACTOR_MODEL"` and match `--size` and `--method` to the checkpoint.

| Benchmark | Workload | Fields to compare |
| --- | --- | --- |
| [serve](serve.py) | 512 input tokens and 128 output tokens | Time to first token (`ttft.mean_ms`), time per subsequent token (`tpot.mean_ms`), request latency (`e2e.mean_ms`) and `kv_cache_bytes` |
| [decode](decode.py) | One decode step after a 639-token prefix | `metrics.bf16_decode_ms`, `metrics.cache_bytes` and the cache append timings |

For peak generation memory in GiB, divide `peak_generation_reserved_bytes` from `serve` by 2³⁰. Compare `source_weights_sha256` and `input_sha256` within each pair to verify that both paths used identical weights and inputs.

## Tests

Run the test suite on the CPU.

```bash
python -m unittest discover -s tests -v
```

[Model tests](../tests/test_models.py) cover optimizer updates, checkpoint loading and cached decoding. [Measurement tests](../tests/test_measurements.py) check FLOP counts, timing windows and cache sizes.
