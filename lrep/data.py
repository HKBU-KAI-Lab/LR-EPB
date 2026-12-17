import itertools
import stat
from pathlib import Path

import torch


def _split_paths(root, corpus):
    root = Path(root)
    if corpus == "local":
        return [root / "train.parquet"], [root / "validation.parquet"]
    if corpus == "fineweb":
        shards = [root / "data" / f"train-{i:05d}-of-00100.parquet" for i in range(100)]
        return shards[:-1], shards[-1:]
    if corpus == "c4":
        base = root / "en"
        train = [base / f"c4-train.{i:05d}-of-01024.json.gz" for i in range(80)]
        val = [base / f"c4-validation.{i:05d}-of-00008.json.gz" for i in range(8)]
        return train, val
    raise ValueError(corpus)


def _check_files(paths):
    seen = set()
    for path in paths:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Expected a data file: {path}")
        key = (info.st_dev, info.st_ino)
        if key in seen:
            raise ValueError(f"Repeated data file: {path}")
        seen.add(key)


def heldout(root, corpus):
    _, val = _split_paths(root, corpus)
    _check_files(val)
    return val


def splits(root, corpus):
    train, val = _split_paths(root, corpus)
    _check_files(train + val)
    return train, val


def tokenizer(path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, model_max_length=512
    )
    if (tok.pad_token_id, tok.eos_token_id) != (0, 1):
        raise ValueError("Expected T5-base")
    return tok


def stream(paths, corpus, training, seed=42):
    import datasets

    ds = datasets.load_dataset(
        "json" if corpus == "c4" else "parquet",
        data_files=list(map(str, paths)),
        split="train",
        streaming=True,
    )
    return ds.shuffle(seed=seed, buffer_size=50000 if training else 1000)


def batches(ds, tok, batch, length=256):
    it = iter(ds)
    while rows := list(itertools.islice(it, batch)):
        yield tok(
            [x["text"] for x in rows],
            max_length=length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        ).input_ids


def validation(paths, corpus, tok):
    parts = []
    count = 0
    for ids in batches(stream(paths, corpus, False), tok, 128):
        counts = ids.ne(0).sum(1).cumsum(0) + count
        n = min(len(ids), int((counts < 10_000_000).sum()) + 1)
        parts.append(ids[:n])
        count = int(counts[n - 1])
        if count >= 10_000_000:
            break
    if not parts:
        raise ValueError("No validation examples")
    if corpus != "local" and count < 10_000_000:
        raise RuntimeError("Incomplete validation stream")
    return torch.cat(parts)


@torch.inference_mode()
def perplexity(model, ids, batch, device):
    import torch.distributed as dist

    active = dist.is_initialized()
    shard = ids[dist.get_rank() :: dist.get_world_size()] if active else ids
    was_training = model.training
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    for x in shard.split(batch):
        x = x.to(device=device, dtype=torch.long)
        mask = x.ne(0)
        labels = x.masked_fill(~mask, -100)
        n = mask[:, 1:].sum()
        if not n.item():
            continue
        loss = model(
            input_ids=x, labels=labels, attention_mask=mask, use_cache=False
        ).loss
        totals[0] += loss.double() * n
        totals[1] += n
    if active:
        dist.all_reduce(totals)
    model.train(was_training)
    loss, n = totals.tolist()
    if n != int(ids[:, 1:].ne(0).sum()) or not n:
        raise ValueError("Target count mismatch")
    import math

    if not math.isfinite(loss):
        raise ValueError("Nonfinite evaluation loss")
    return {"ppl": math.exp(loss / n), "targets": int(n), "nll": loss / n}
