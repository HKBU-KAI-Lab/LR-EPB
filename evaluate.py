import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from lrep.checkpoints import load_checkpoint
from lrep.data import heldout, perplexity, tokenizer, validation


@torch.inference_mode()
def scores(model, tok, context, choices, device):
    prefix = len(tok(context, add_special_tokens=False).input_ids)
    enc = tok(
        [context + x for x in choices],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ).to(device)
    ids = enc.input_ids
    logp = F.log_softmax(
        model(input_ids=ids, attention_mask=enc.attention_mask, use_cache=False).logits,
        dim=-1,
    )
    selected = logp[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
    spans = enc.attention_mask[:, 1:].bool()
    spans[:, : max(0, prefix - 1)] = False
    if not spans.any(1).all():
        raise ValueError("Empty completion")
    return (selected.masked_fill(~spans, 0).sum(1) / spans.sum(1)).argmax().item()


@torch.inference_mode()
def lambada(model, tok, text, device):
    words = text.rstrip().split()
    if len(words) < 2:
        return None
    word = words[-1].lower().strip(".,;:!?\"'")
    n = len(tok(" " + word, add_special_tokens=False).input_ids)
    ids = tok(
        " ".join(words[:-1]) + " " + word,
        add_special_tokens=False,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).input_ids.to(device)
    if not n or ids.size(1) <= n:
        return None
    predicted = model(input_ids=ids, use_cache=False).logits[0, -n - 1 : -1].argmax(-1)
    return (
        tok.decode(predicted, skip_special_tokens=True)
        .strip()
        .lower()
        .strip(".,;:!?\"'")
        == word
    )


def downstream(model, tok, root, device):
    from datasets import load_dataset

    tasks = {
        "ai2_arc": "ai2_arc/ARC-Challenge/test-00000-of-00001.parquet",
        "hellaswag": "hellaswag/data/validation-00000-of-00001.parquet",
        "lambada_openai": "lambada_openai/default/test/default.parquet",
    }
    results = {}
    for task, name in tasks.items():
        rows = load_dataset(
            "parquet", data_files=str(root / name), split="train", streaming=True
        )
        count = correct = 0
        for x in rows:
            if task == "hellaswag":
                ok = scores(model, tok, x["ctx"], x["endings"], device) == int(
                    x["label"]
                )
            elif task == "ai2_arc":
                labels = x["choices"]["label"]
                prediction = scores(
                    model,
                    tok,
                    f"Question: {x['question']}\nAnswer:",
                    [" " + t for t in x["choices"]["text"]],
                    device,
                )
                label = x["answerKey"]
                ok = (
                    prediction == int(label) - 1
                    if label.isdigit()
                    else labels[prediction] == label
                )
            else:
                ok = lambada(model, tok, x["text"], device)
            if ok is not None:
                count += 1
                correct += int(ok)
        p = correct / count
        results[task] = dict(
            correct=correct,
            total=count,
            accuracy=p,
            stderr=math.sqrt(p * (1 - p) / count),
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Evaluate a released checkpoint on the held-out corpus or zero-shot tasks."
    )
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--task", choices=["ppl", "downstream"], default="ppl")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda")
    cli = p.parse_args()
    tok = tokenizer(cli.tokenizer)
    meta = json.loads((cli.checkpoint / "checkpoint.json").read_text())
    model = load_checkpoint(
        cli.checkpoint,
        cli.device,
        torch.float32 if cli.device == "cpu" else torch.bfloat16,
    )
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    if cli.task == "downstream":
        result = downstream(model, tok, cli.data, cli.device)
    else:
        corpus = meta["corpus"]
        paths = heldout(cli.data, corpus)
        ids = validation(paths, corpus, tok)
        result = perplexity(model, ids, cli.batch, cli.device)
    print(json.dumps(dict(checkpoint=meta["id"], **result), indent=2))
