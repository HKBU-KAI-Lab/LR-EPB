import json
from itertools import product
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from lrep.checkpoints import legacy_identifier, load_checkpoint, resolve_metadata, save
from lrep.flops import counter
from lrep.model import build, optimizer
from lrep.protocol import METHODS, SIZES, architecture, recipe


class Settings(unittest.TestCase):
    def test_quality(self):
        for size, method, budget in product(SIZES, METHODS, ("tokens", "flops")):
            a = recipe(size, method, budget)
            self.assertEqual(a.budget, budget)
            self.assertEqual(
                a.world_size * a.batch_size * a.gradient_accumulation,
                a.total_batch_size,
            )
            self.assertEqual((a.lr, a.beta1, a.beta2), (0.003, 0.9, 0.95))
            self.assertEqual(recipe(size, method, budget, "c4").corpus, "c4")
            if method == "loro":
                self.assertEqual(a.lora_alpha, a.rank)


class Training(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.config = dict(
            architecture("60m"),
            hidden_size=128,
            intermediate_size=192,
            num_hidden_layers=1,
            num_attention_heads=4,
            vocab_size=300,
        )
        self.ids = torch.randint(2, 300, (2, 9))

    def make(self, a, mode="base"):
        return build(a, dtype=torch.float32, config=self.config, checkpoint=mode)

    def test_custom_projections(self):
        from lrep.options import parse_training

        for method in ("galore", "golore", "fira", "apollo"):
            for side in ("left", "right"):
                with self.subTest(method=method, side=side):
                    flags = [
                        "--method",
                        method,
                        "--proj-type",
                        side,
                        "--rank",
                        "8",
                        "--projection-scale",
                        "0.07",
                        "--update-proj-gap",
                        "1",
                        "--eps",
                        "0.00001",
                        "--target-modules",
                        "up_proj",
                        "down_proj",
                    ]
                    if method == "apollo":
                        flags += [
                            "--apollo-proj",
                            "svd",
                            "--apollo-scale-type",
                            "channel",
                        ]
                    _, a = parse_training(flags)
                    model, implementation = self.make(a)
                    opt = optimizer(model, implementation, a)
                    group = next(g for g in opt.param_groups if "rank" in g)
                    self.assertEqual(
                        (group["rank"], group["scale"], group["proj_type"]),
                        (8, 0.07, side),
                    )
                    self.assertEqual(len(group["params"]), 2)
                    self.assertEqual(group["eps"], 1e-5)
                    for _ in range(2):
                        opt.zero_grad()
                        model(input_ids=self.ids, labels=self.ids).loss.backward()
                        opt.step()
                    self.assertTrue(
                        all(torch.isfinite(p).all() for p in model.parameters())
                    )

    def test_custom_optimizer_parameters(self):
        from lrep.options import parse_training

        _, a = parse_training(
            "--method alice --rank 12 --alice-leading-basis 4 --alice-update-interval 2 --alice-alpha-c 0.15 --alice-alpha-scale 0.27 --alice-gamma 1.12 --alice-beta3 0.81 --alice-comp-beta 0.76 --alice-adam-beta2 0.92 --eps 1e-5".split()
        )
        model, implementation = self.make(a)
        opt = optimizer(model, implementation, a)
        self.assertEqual((opt.rank, opt.leading_basis, opt.update_interval), (12, 4, 2))
        self.assertEqual(
            (
                opt.alpha_c,
                opt.alpha_scale,
                opt.gamma,
                opt.beta3,
                opt.comp_ema_beta,
                opt.eps,
            ),
            (0.15, 0.27, 1.12, 0.81, 0.76, 1e-5),
        )
        self.assertEqual(opt.param_groups[-1]["adam_beta2"], 0.92)
        _, a = parse_training(
            "--method sinkgd --lr 0.04 --sink-lr-scale 0.25 --sinkhorn-iters 3 --eps 0.00002 --sinkgd-eps 0.00001".split()
        )
        model, implementation = self.make(a)
        opt = optimizer(model, implementation, a)
        self.assertEqual(opt.adamw.param_groups[0]["eps"], 2e-5)
        self.assertEqual(
            (opt.sink.sinkhorn_iters, opt.sink.eps, opt.sink.param_groups[0]["lr"]),
            (3, 1e-5, 0.01),
        )

    def test_refresh(self):
        for m in ("alice", "loro", "galore", "golore", "fira", "apollo"):
            with self.subTest(method=m):
                a = recipe("60m", m)
                a.rank = a.alice_rank = 16
                a.alice_leading_basis = 4
                a.cycle_length = a.update_proj_gap = a.alice_update_interval = 2
                model, method = self.make(a)
                opt = optimizer(model, method, a)
                for i in range(3):
                    opt.zero_grad(set_to_none=True)
                    with counter():
                        model(input_ids=self.ids, labels=self.ids).loss.backward()
                        opt.step()
                    if m == "loro":
                        self.assertEqual(opt.is_exact, i == 1)
                self.assertTrue(
                    all(torch.isfinite(p).all() for p in model.parameters())
                )

    def test_relora_transition(self):
        a = recipe("60m", "relora", dense_steps=2000)
        model, method = self.make(a)
        p = next(model.projections())
        self.assertTrue(p.weight.requires_grad)
        change = method.on_step_begin(2000, model, args=a)
        self.assertFalse(p.weight.requires_grad)
        self.assertTrue(p.lora_A.weight.requires_grad)
        opt = change["optimizer"]
        opt.zero_grad()
        model(input_ids=self.ids, labels=self.ids).loss.backward()
        opt.step()
        self.assertNotEqual(p.lora_B.weight.count_nonzero(), 0)
        before = model(input_ids=self.ids).logits
        change = method.on_step_begin(4000, model, args=a)
        self.assertEqual(p.lora_B.weight.count_nonzero(), 0)
        self.assertFalse(change["optimizer"].state)
        torch.testing.assert_close(
            before, model(input_ids=self.ids).logits, atol=1e-5, rtol=1e-4
        )

    def test_structural_checkpointing(self):
        for m in ("vanilla", "cola", "loro"):
            with self.subTest(method=m):
                a = recipe("60m", m, systems=True)
                a.rank = 32
                torch.manual_seed(83)
                direct, _ = self.make(a)
                torch.manual_seed(83)
                ac, _ = self.make(a, "ac")
                torch.testing.assert_close(
                    direct(input_ids=self.ids).logits,
                    ac(input_ids=self.ids).logits,
                    atol=1e-5,
                    rtol=1e-4,
                )

    def test_roundtrip(self):
        for m in ("full", "vanilla", "cola", "loro", "sltrain", "relora"):
            with self.subTest(method=m), TemporaryDirectory() as root:
                a = recipe("60m", m, systems=True)
                model, _ = self.make(a)
                path = save(model, a, Path(root), 10000, measured_flops=123)
                with patch("lrep.model.architecture", return_value=self.config):
                    loaded = load_checkpoint(path)
                torch.testing.assert_close(
                    loaded(input_ids=self.ids).logits, model(input_ids=self.ids).logits
                )

    def test_release_and_legacy_formats(self):
        a = recipe("60m", "full")
        model, _ = self.make(a)
        with (
            TemporaryDirectory() as d,
            patch("lrep.model.architecture", return_value=self.config),
        ):
            p = save(model, a, d, 10000, measured_flops=234)
            self.assertEqual(p.name, "lrep-60m-full-matched-tokens")
            f = p / "checkpoint.json"
            current = json.loads(f.read_bytes())
            self.assertEqual(current["format_version"], 2)
            self.assertEqual((current["step"], current["measured_flops"]), (10000, 234))
            compact = {
                k: v for k, v in current.items() if k not in ("step", "measured_flops")
            }
            legacy = dict(
                compact, format_version=1, step=10000, id=legacy_identifier(a, 10000)
            )
            for record in (compact, legacy):
                f.write_text(json.dumps(record))
                self.assertEqual(resolve_metadata(record).method, "full")
                loaded = load_checkpoint(p)
                torch.testing.assert_close(
                    loaded(input_ids=self.ids).logits, model(input_ids=self.ids).logits
                )
            for invalid in (
                dict(legacy, step=9999),
                dict(compact, format_version=1),
                dict(compact, format_version=3),
                dict(compact, id="other"),
                dict(compact, model={"rank": 128}),
                dict(compact, budget="flops"),
            ):
                with self.assertRaises(ValueError):
                    resolve_metadata(invalid)

    def test_inference_options(self):
        a = recipe("1b", "cola", "flops")
        self.assertFalse(a.cola_only_lr_act)
        data = dict(
            format_version=2,
            size="1b",
            method="cola",
            corpus="fineweb",
            budget="flops",
            id="lrep-1b-cola-matched-flops",
            model=dict(rank=512, cola_lr_act="silu", cola_only_lr_act=True),
        )
        self.assertTrue(resolve_metadata(data).cola_only_lr_act)
        self.assertFalse(recipe("1b", "cola", "flops").cola_only_lr_act)
        for change in (
            dict(rank=0),
            dict(rank=2049),
            dict(cola_only_lr_act="false"),
            dict(cola_lr_act="unknown"),
        ):
            with self.assertRaises(ValueError):
                resolve_metadata(dict(data, model={**data["model"], **change}))

    def test_snapshot_and_endpoint(self):
        a = recipe("60m", "relora", dense_steps=2000)
        model, method = self.make(a)
        with (
            TemporaryDirectory() as root,
            patch("lrep.model.architecture", return_value=self.config),
        ):
            shot = save(model, a, root, 2000, snapshot=True)
            self.assertEqual(shot.parent, Path(root) / "snapshots" / "002000")
            self.assertFalse(next(load_checkpoint(shot).projections()).lora_enabled)
            method.on_step_begin(2000, model, args=a)
            end = save(model, a, root, 10000)
            self.assertEqual(end.name, shot.name)
            self.assertTrue(next(load_checkpoint(end).projections()).lora_enabled)
            with self.assertRaises(FileExistsError):
                save(model, a, root, 10000)

    def test_custom_factors(self):
        for method, opts in (
            ("vanilla", dict(train_scaling=True, init_type="xavier", lora_dropout=0.1)),
            ("sltrain", dict(random_subspace=True, sparse_ratio=0.02)),
            ("cola", dict(cola_lr_act="relu", cola_only_lr_act=True)),
            ("loro", dict(lora_alpha=20, exact_interval=2)),
            ("relora", dict(lora_alpha=14, merge_interval=2)),
        ):
            a = recipe(
                "60m", method, rank=16, target_modules=["v_proj", "o_proj"], **opts
            )
            with (
                self.subTest(method=method),
                TemporaryDirectory() as root,
                patch("lrep.model.architecture", return_value=self.config),
            ):
                model, _ = self.make(a)
                model.eval()
                path = save(model, a, root, 1)
                loaded = load_checkpoint(path)
                torch.testing.assert_close(
                    model(input_ids=self.ids).logits, loaded(input_ids=self.ids).logits
                )
                meta = json.loads((path / "checkpoint.json").read_text())
                self.assertEqual(meta["model"]["target_modules"], a.target_modules)
                meta["model"]["target_modules"] = ["invalid"]
                with self.assertRaises(ValueError):
                    resolve_metadata(meta)

    def test_custom_rank(self):
        from lrep.options import parse_training

        with (
            TemporaryDirectory() as d,
            patch("lrep.model.architecture", return_value=self.config),
        ):
            for m in ("cola", "vanilla", "sltrain", "loro", "relora"):
                _, a = parse_training(
                    ["--method", m, "--rank", "16", "--corpus", "local"]
                )
                model, _ = self.make(a)
                path = save(model, a, d, 1)
                loaded = load_checkpoint(path)
                torch.testing.assert_close(
                    model(input_ids=self.ids).logits, loaded(input_ids=self.ids).logits
                )

    def test_measured_pairs(self):
        from compare_ppl import compare
        from lrep.checkpoints import inspect_checkpoint

        with TemporaryDirectory() as root:
            first, second = Path(root) / "one", Path(root) / "two"
            for budget, folder, ppl in (
                ("tokens", first, 21.2),
                ("flops", second, 20.8),
            ):
                a = recipe("60m", "full", budget)
                model, _ = self.make(a)
                endpoint = save(model, a, folder, 10000, measured_flops=12)
                inspect_checkpoint(endpoint)
                (folder / "recipe.json").write_text(json.dumps(vars(a)))
                (folder / "metrics.jsonl").write_text(
                    json.dumps(dict(updates=10000, ppl=ppl, flops=12))
                )
            result = compare(first, second)
            self.assertEqual(result["delta_ppl"], -0.4)
            self.assertFalse(result["flops"]["target_reached"])
            (endpoint / "model.safetensors").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                inspect_checkpoint(endpoint)
