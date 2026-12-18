# Preparing data for LR-EPB

Run these commands in Bash from the repository root after [installing the dependencies](README.md#install). The Hugging Face CLI (`hf`) is included. Download the tokenizer and **one** corpus. Training streams the files from disk and tokenizes examples on the fly.

## T5-base tokenizer

```bash
hf download google-t5/t5-base config.json spiece.model tokenizer.json \
  --revision a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 \
  --local-dir data/tokenizer
```

## FineWeb-Edu

The [shuffled 100BT subset](https://huggingface.co/datasets/HuggingFaceFW/fineweb_edu_100BT-shuffled/tree/be6b2a50d3a9c60d330c45384e80c7863cd3a25d/data) takes about 303 GB. The last shard is reserved for validation before the training stream is shuffled.

```bash
hf download HuggingFaceFW/fineweb_edu_100BT-shuffled \
  data/train-{00000..00099}-of-00100.parquet \
  --repo-type dataset --revision be6b2a50d3a9c60d330c45384e80c7863cd3a25d \
  --local-dir data/fineweb
```

Keep the inner `data/` directory. Training uses `data/fineweb/data/train-00000-of-00100.parquet` through shard `00098`. Validation uses shard `00099`. Run `python train.py --corpus fineweb` to train with these files.

## C4 English

This subset of [C4](https://huggingface.co/datasets/allenai/c4/tree/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en) takes about 26 GB. It uses the first 80 English training shards and all eight English validation shards.

```bash
hf download allenai/c4 \
  en/c4-train.{00000..00079}-of-01024.json.gz \
  en/c4-validation.{00000..00007}-of-00008.json.gz \
  --repo-type dataset --revision 1588ec454efa1a09f29cd18ddd04fe05fc8653a2 \
  --local-dir data/c4
```

Leave the compressed files under `data/c4/en/`. Run `python train.py --corpus c4` to train with these files.

## Check the data locally

Set `CORPUS` to `fineweb` or `c4`. This checks the split paths and tokenizes two validation examples on CPU.

```bash
CORPUS=fineweb
python - "$CORPUS" <<'PY'
import sys
from pathlib import Path

from lrep.data import batches, splits, stream, tokenizer

corpus = sys.argv[1]
train, valid = splits(Path("data") / corpus, corpus)
tok = tokenizer("data/tokenizer")
examples = stream(valid, corpus, training=False)
ids = next(batches(examples, tok, batch=2))
print(len(train), "training shards,", len(valid), "validation shards")
print("Batch shape", tuple(ids.shape))
PY
```

Expect 99 training shards and 1 validation shard for FineWeb-Edu, or 80 and 8 for C4. The batch shape should be `(2, 256)`.

## How examples become model inputs

- [The data loader](lrep/data.py) reads the `text` field from each row. Training shuffles the stream with a 50,000-example buffer and the run seed (default 42). Distributed training partitions the shuffled stream across processes.
- Each row becomes one sequence. T5-base truncates or pads it to `--max-length` (default 256). The trainer masks padding tokens (ID 0) in attention and excludes them from the loss.
- Validation uses a separate shuffle buffer of 1,000 examples, a fixed seed of 42 and a sequence length of 256. It stops after the first complete example that brings the count to at least 10 million non-padding tokens. Perplexity weights the loss by the number of non-padding next-token targets.

For other storage locations, pass `--data` and `--tokenizer` to the training or evaluation command. For your own data, see [Train on your own data](README.md#train-on-your-own-data).
