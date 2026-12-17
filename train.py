import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from lrep.options import parse_training


def run(cli, a, device):
    import random

    import numpy as np
    import torch
    import torch.distributed as dist
    from datasets.distributed import split_dataset_by_node

    from lrep.data import batches, splits, stream, tokenizer, validation
    from lrep.model import build

    rank = dist.get_rank()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    files, val = splits(cli.data, a.corpus)
    tok = tokenizer(cli.tokenizer)
    ids = None if cli.profile_only else validation(val, a.corpus, tok)
    if ids is not None:
        a.validation_sha256 = hashlib.sha256(
            ids.numpy().astype("<i4", copy=False).tobytes()
        ).hexdigest()
    ds = split_dataset_by_node(
        stream(files, a.corpus, True, seed=a.seed), rank=rank, world_size=a.world_size
    )
    if rank == 0:
        cli.out.mkdir(parents=True, exist_ok=False)
        (cli.out / "recipe.json").write_text(json.dumps(vars(a), indent=2) + "\n")
    dist.barrier()
    source = iter(batches(ds, tok, a.batch_size, a.max_length))
    model, method = build(a, device, dtype=getattr(torch, a.dtype))
    from lrep.training import fit

    fit(a, model, method, source, ids, device, cli.out, profile_only=cli.profile_only)


def main():
    cli, a = parse_training()
    if cli.show:
        print(
            json.dumps(
                dict(
                    vars(a),
                    data=str(cli.data),
                    tokenizer=str(cli.tokenizer),
                    out=str(cli.out),
                    device=cli.device,
                ),
                indent=2,
            )
        )
        return
    if cli.out.exists():
        raise FileExistsError(f"Choose a new output directory with --out: {cli.out}")
    for folder in (cli.data, cli.tokenizer):
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Missing {folder}. See README.md for data preparation."
            )
    import torch
    import torch.distributed as dist

    device = torch.device(cli.device)
    backend = "gloo"
    if cli.device == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        if a.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Training on CUDA requires BF16 support")
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        backend = "nccl"
    with TemporaryDirectory() as tmp:
        if "RANK" in os.environ:
            dist.init_process_group(backend)
        else:
            store = (Path(tmp) / "store").resolve().as_uri()
            dist.init_process_group(backend, init_method=store, rank=0, world_size=1)
        try:
            if dist.get_world_size() != a.world_size:
                raise ValueError("Unexpected world size")
            run(cli, a, device)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
