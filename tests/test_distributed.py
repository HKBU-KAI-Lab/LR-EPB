import json
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lrep.model import build
from lrep.protocol import architecture, recipe
from lrep.training import fit


def worker(rank, root):
    torch.set_num_threads(1)
    root = Path(root)
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=75),
    )
    try:
        for name, budget in (
            ("relora", "tokens"),
            ("full", "flops"),
            ("vanilla", "flops"),
            ("alice", "flops"),
        ):
            torch.manual_seed(42)
            a = recipe("60m", name, budget)
            a.world_size = 2
            a.gradient_accumulation = 2
            a.batch_size = 2
            a.max_length = 8
            a.total_batch_size = 8
            a.num_training_steps = 4
            a.rank = 16
            a.relora_full_rank_steps = 1
            a.relora = 2
            a.profile_updates = 2
            if name == "alice":
                a.alice_rank = 16
                a.alice_leading_basis = 4
                a.alice_update_interval = 2
            if name == "full":
                a.max_train_flops = 1
            cfg = dict(
                architecture("60m"),
                hidden_size=64,
                intermediate_size=128,
                vocab_size=300,
                num_hidden_layers=1,
                num_attention_heads=4,
            )
            model, method = build(a, dtype=torch.float32, config=cfg)
            ids = torch.randint(2, 300, (5, 8))
            ids[-1, -2:] = 0
            source = iter([ids[rank : rank + 2]] * (9 + rank))
            folder = root / name
            folder.mkdir(exist_ok=True)
            fit(a, model, method, source, ids, torch.device("cpu"), folder)
            for p in model.parameters():
                ref = p.detach().clone()
                dist.broadcast(ref, src=0)
                torch.testing.assert_close(p, ref)
            if name == "relora":
                profile = root / "profile"
                profile.mkdir(exist_ok=True)
                if rank == 0:
                    (profile / "recipe.json").write_text(json.dumps(vars(a)))
                model, method = build(a, dtype=torch.float32, config=cfg)
                source = iter([ids[rank : rank + 2]] * 8)
                fit(
                    a,
                    model,
                    method,
                    source,
                    None,
                    torch.device("cpu"),
                    profile,
                    profile_only=True,
                )
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist.is_gloo_available(), "Gloo required")
class Distributed(unittest.TestCase):
    def test_stopping_and_sharding(self):
        try:
            dist.ProcessGroupGloo.create_device(hostname="127.0.0.1")
        except RuntimeError as exc:
            if "unsupported gloo device" in str(exc):
                self.skipTest("This PyTorch build has no Gloo transport")
            raise
        with TemporaryDirectory() as root:
            mp.spawn(worker, args=(root,), nprocs=2, join=True)
            from summarize_flops import rows

            profile = Path(root) / "profile"
            result = list(rows(profile))
            self.assertEqual([r["sampled"] for r in result], [1, 2])
            self.assertFalse((profile / "metrics.jsonl").exists())
            self.assertFalse(list(profile.glob("*/checkpoint.json")))
            for name, steps in (
                ("full", 1),
                ("relora", 4),
                ("vanilla", 4),
                ("alice", 4),
            ):
                d = Path(root) / name
                row = json.loads((d / "metrics.jsonl").read_text())
                self.assertEqual(row["updates"], steps)
                self.assertEqual(row["tokens"], steps * 64)
                self.assertEqual(row["targets"], 33)
                self.assertGreater(row["flops"], 0)
                cost = json.loads((d / "flops.json").read_text())
                self.assertEqual(cost["total_flops"], row["flops"])
                if name == "relora":
                    self.assertEqual(cost["phases"]["dense"]["updates"], 1)
                    adapters = cost["phases"]["adapter"]
                    self.assertEqual(len(adapters["samples"]), 2)
                    self.assertEqual(adapters["merges"], 1)
                    self.assertGreater(adapters["merge_flops"], 0)
                if name == "alice":
                    first, second = cost["phases"]["training"]["samples"]
                    self.assertNotIn("alice_refresh_flops", first)
                    detail = second["alice_refresh_flops"]
                    self.assertEqual(detail["eigh"], 8 * 2 * 4 * 16**3)
                    self.assertGreater(detail["geqrf"], 0)
                    self.assertGreater(detail["ormqr"], 0)
                    self.assertEqual(
                        second["flops"],
                        second["counter"] + sum(second["corrections"].values()),
                    )
                    self.assertEqual(
                        row["flops"], 2 * (first["flops"] + second["flops"])
                    )
                paths = list(d.glob("*/checkpoint.json"))
                self.assertEqual(len(paths), 1)
                saved = json.loads(paths[0].read_text())
                self.assertEqual(saved["format_version"], 2)
                self.assertEqual(saved["id"], paths[0].parent.name)
                self.assertEqual(saved["step"], steps)
                self.assertEqual(saved["measured_flops"], row["flops"])
