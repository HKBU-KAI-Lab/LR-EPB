import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

from lrep.data import _split_paths


DATASETS = {
    "fineweb": (
        "HuggingFaceFW/fineweb_edu_100BT-shuffled",
        "be6b2a50d3a9c60d330c45384e80c7863cd3a25d",
    ),
    "c4": ("allenai/c4", "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"),
}


def main():
    parser = argparse.ArgumentParser(
        description="Download T5-base and the selected corpus."
    )
    parser.add_argument(
        "--corpus",
        choices=(*DATASETS, "local"),
        required=True,
        help="Select local to download only the tokenizer.",
    )
    parser.add_argument("--data", type=Path, help="Default: data/<corpus>")
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer"))
    args = parser.parse_args()

    for filename in ("config.json", "spiece.model", "tokenizer.json"):
        hf_hub_download(
            "google-t5/t5-base",
            filename,
            revision="a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1",
            local_dir=args.tokenizer,
        )
    if args.corpus == "local":
        return

    repo_id, revision = DATASETS[args.corpus]
    root = args.data or Path("data") / args.corpus
    train, validation = _split_paths(Path("."), args.corpus)
    for path in train + validation:
        hf_hub_download(
            repo_id,
            path.as_posix(),
            repo_type="dataset",
            revision=revision,
            local_dir=root,
        )


if __name__ == "__main__":
    main()
