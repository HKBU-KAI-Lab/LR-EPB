import argparse
from pathlib import Path

import torch

from lrep.checkpoints import load_checkpoint
from lrep.data import tokenizer


@torch.inference_mode()
def generate(model, ids, count, eos=1):
    if ids.ndim != 2 or ids.size(0) != 1 or ids.size(1) == 0:
        raise ValueError("Expected a single nonempty input")
    if count < 1 or ids.size(1) + count > 2048:
        raise ValueError("Use a positive token count and at most 2048 total positions")
    past = None
    continuation = []
    for _ in range(count):
        out = model(input_ids=ids, past_key_values=past, use_cache=True)
        past = out.past_key_values
        ids = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        continuation.append(ids.item())
        if continuation[-1] == eos:
            break
    return continuation


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Greedy continuation from a local LR-EPB model and T5 tokenizer."
    )
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--text", required=True)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--device", default="cpu")
    cli = p.parse_args()
    tok = tokenizer(cli.tokenizer)
    dtype = torch.bfloat16 if cli.device.startswith("cuda") else torch.float32
    model = load_checkpoint(cli.checkpoint, cli.device, dtype)
    ids = tok(cli.text, add_special_tokens=False, return_tensors="pt").input_ids.to(
        cli.device
    )
    print(
        tok.decode(
            generate(model, ids, cli.tokens, tok.eos_token_id), skip_special_tokens=True
        )
    )
