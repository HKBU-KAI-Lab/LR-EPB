import json
import subprocess
import sys
import unittest
from pathlib import Path

from lrep.protocol import (
    SIZES,
    architecture,
    multiplier,
    progress,
    recipe,
)


class Protocol(unittest.TestCase):
    def test_default(self):
        from lrep.options import parse_training

        _, a = parse_training([])
        self.assertEqual(
            (a.method, a.size, a.beta1, a.beta2), ("full", "60m", 0.9, 0.95)
        )
        self.assertEqual(
            a.total_batch_size, a.world_size * a.batch_size * a.gradient_accumulation
        )
        for size in SIZES:
            for budget in ("tokens", "flops"):
                r = recipe(size, "full", budget)
                self.assertEqual(r.budget, budget)
                self.assertEqual(
                    progress(r, r.num_training_steps, r.max_train_flops or 0), 1
                )
        self.assertEqual(recipe("1b", "sinkgd", "flops").budget, "flops")
        self.assertEqual(recipe("350m", "full", "tokens", "c4").corpus, "c4")

    def test_one_step_training(self):
        from lrep.options import parse_training

        _, a = parse_training(["--steps", "1", "--world-size", "1", "--show"])
        self.assertEqual(multiplier(a, 0, 0.0), 1.0)

    def test_architecture(self):
        for i, s in enumerate(SIZES):
            c = architecture(s)
            self.assertEqual(
                tuple(
                    c[k]
                    for k in (
                        "hidden_size",
                        "intermediate_size",
                        "num_hidden_layers",
                        "num_attention_heads",
                    )
                ),
                [
                    (512, 1376, 8, 8),
                    (768, 2048, 12, 12),
                    (1024, 2736, 24, 16),
                    (2048, 5461, 24, 32),
                ][i],
            )

    def test_shared_defaults(self):
        from lrep.options import parse_training

        for size in SIZES:
            for method in ("full", "galore", "alice", "cola"):
                args = ["--size", size, "--method", method]
                _, a = parse_training(args)
                _, f = parse_training(args + ["--budget", "flops"])
                self.assertEqual((a.lr, a.beta1, a.beta2), (0.003, 0.9, 0.95))
                self.assertEqual((a.num_training_steps, a.batch_size), (10000, 8))
                self.assertIsNone(a.max_train_flops)
                self.assertIsNone(f.num_training_steps)
                self.assertEqual(f.max_train_flops, 1000 * 10**15)
                if method != "full":
                    self.assertEqual(
                        getattr(a, "rank", getattr(a, "alice_rank", None)), 128
                    )

    def test_custom_budget(self):
        from lrep.options import parse_training

        _, a = parse_training(
            "--steps 120 --warmup-ratio 0.25 --min-lr-ratio 0.2 --cycle-length 0 --lr 0.0008".split()
        )
        self.assertEqual(
            (a.num_training_steps, a.warmup_steps, a.lr), (120, 30, 0.0008)
        )
        self.assertEqual(multiplier(a, 120, 1.0), 0.2)
        _, a = parse_training(
            "--target-pflops 0.75 --eval-pflops 0.1 --profile-updates 1".split()
        )
        from lrep.flops import Meter

        meter = Meter(a)
        self.assertEqual(a.max_train_flops, 750000000000000)
        self.assertTrue(meter.update(1, 250000000000000))
        self.assertEqual(meter.next_eval, 300000000000000)

    def test_schedule(self):
        a = recipe("130m", "galore", "flops")
        self.assertAlmostEqual(progress(a, 1, a.max_train_flops / 2), 0.5)
        self.assertEqual(multiplier(a, 500, 0.05), 0.5)
        self.assertEqual(multiplier(a, 2000, 0.1), 1.0)
        self.assertAlmostEqual(multiplier(a, 20000, 1.0), 0.1)
        self.assertGreater(multiplier(a, 5000, 0.25), multiplier(a, 7500, 0.375))

    def test_profiles(self):
        from lrep.options import benchmark_settings

        for size in SIZES:
            for length in (256, 512, 1024):
                c = dict(kind="throughput", size=size, method="full", length=length)
                self.assertEqual(benchmark_settings(c).total_batch_size, 128)
            mem = benchmark_settings(
                dict(kind="memory", size=size, method="full", length=256)
            )
            self.assertEqual((mem.batch_size, mem.gradient_accumulation), (8, 4))

        from lrep.flops import Meter

        meter = Meter()
        self.assertFalse(meter.update(1, 30 * 10**15))
        self.assertTrue(meter.update(2, 30 * 10**15))
        self.assertFalse(meter.update(3))


class Commands(unittest.TestCase):
    def cli(self, *args, error=None):
        proc = subprocess.run(
            [sys.executable, *args],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2 if error else 0, proc.stderr)
        if error:
            self.assertIn(error, proc.stderr)
        return proc.stdout

    def test_launch_and_preview(self):
        a = json.loads(
            self.cli(
                "train.py",
                "--show",
                "--world-size",
                "4",
                "--batch-size",
                "16",
                "--beta1",
                "0.8",
                "--beta2",
                "0.97",
                "--lr",
                "0.0007",
            )
        )
        self.assertEqual((a["beta1"], a["beta2"], a["lr"]), (0.8, 0.97, 0.0007))
        self.assertEqual(a["gradient_accumulation"], 8)
        x = json.loads(
            self.cli(
                "train.py",
                "--show",
                "--method",
                "fira",
                "--rank",
                "64",
                "--projection-scale",
                "0.125",
                "--update-proj-gap",
                "42",
                "--batch-size",
                "2",
                "--gradient-accumulation",
                "3",
                "--world-size",
                "1",
            )
        )
        self.assertEqual(
            (x["rank"], x["galore_scale"], x["update_proj_gap"], x["total_batch_size"]),
            (64, 0.125, 42, 6),
        )
        b = json.loads(
            self.cli(
                "benchmark.py",
                "throughput",
                "--show",
                "--method",
                "loro",
                "--rank",
                "32",
                "--length",
                "384",
                "--batch",
                "7",
                "--accumulation",
                "3",
            )
        )
        self.assertEqual(
            (b["custom_rank"], b["batch"], b["length"], b["accumulation"]),
            (32, 7, 384, 3),
        )

    def test_method_overrides_match_measurements(self):
        for args in (
            "--method alice --rank 48 --alice-leading-basis 8 --alice-beta3 0.87 --alice-gamma 1.05 --alice-alpha-c 0 --alice-alpha-scale 0.18 --alice-comp-beta 0.84 --alice-adam-beta2 0.91",
            "--method apollo --rank 16 --projection-scale 0.3 --apollo-proj svd --apollo-scale-type tensor --apollo-scale-front --disable-nl",
            "--method fira --projection-scale 0.075 --proj-type left --target-modules q_proj v_proj",
            "--method relora --merge-interval 19 --lora-alpha 12",
            "--method sinkgd --sink-lr-scale 0.2 --sinkhorn-iters 2 --sinkgd-eps 1e-5",
            "--method sltrain --random-subspace --sparse-ratio 0.06 --train-scaling",
            "--method loro --init-type kaiming --rank 24 --exact-interval 40 --lora-dropout 0.2",
            "--method cola --cola-lr-act gelu --cola-only-lr-act",
        ):
            flags = (
                args
                + " --size 1b --lr 0.0007 --eps 0.00001 --weight-decay 0.13 --grad-clipping 0.4 --show"
            ).split()
            training = json.loads(self.cli("train.py", *flags))
            job = json.loads(self.cli("benchmark.py", "throughput", *flags))
            for key, val in job["settings"].items():
                self.assertEqual(training[key], val, (args, key))
            self.assertEqual(job["settings"]["lr"], 0.0007)
            self.assertEqual(job["settings"]["eps"], 0.00001)

    def test_memory_settings(self):
        flags = "memory --size 130m --method cola --rank 48 --length 384 --batch 5 --accumulation 1 --checkpoint ac --backend flash --short-window --show".split()
        result = json.loads(self.cli("benchmark.py", *flags))
        self.assertEqual(result["tokens_per_update"], 1920)
        self.assertEqual(result["settings"]["rank"], 48)
        self.assertTrue(result["short_window"])
        self.assertEqual((result["backend"], result["checkpoint"]), ("flash", "ac"))

    def test_inference_settings(self):
        for mode, length in (("serve", 512), ("decode", 639)):
            flags = "--size 60m --method loro --path absorbed --batch 3 --rank 16 --show".split()
            result = json.loads(self.cli("benchmark.py", mode, *flags))
            self.assertEqual((result["prefill_length"], result["batch"]), (length, 3))
            self.assertEqual((result["path"], result["custom_rank"]), ("absorbed", 16))
            self.assertNotIn("settings", result)
            self.cli(
                "benchmark.py",
                mode,
                *flags,
                "--weights",
                "model",
                error="checkpoint supplies",
            )
            self.cli(
                "benchmark.py", mode, "--path", "absorbed", error="Absorption requires"
            )

    def test_measurement_defaults(self):
        base = json.loads(self.cli("benchmark.py", "--show"))
        self.assertEqual(
            (base["batch"], base["accumulation"], base["tokens_per_update"]),
            (8, 16, 32768),
        )
        self.assertEqual(base["settings"]["beta2"], 0.95)
        job = json.loads(
            self.cli(
                "benchmark.py",
                "throughput",
                "--method",
                "loro",
                "--rank",
                "64",
                "--batch",
                "3",
                "--accumulation",
                "2",
                "--length",
                "128",
                "--show",
            )
        )
        self.assertEqual(job["tokens_per_update"], 768)
        self.assertEqual(job["settings"]["rank"], 64)
        self.assertEqual(job["settings"]["lora_alpha"], 64)
        self.cli(
            "benchmark.py",
            "decode",
            "--size",
            "1b",
            "--method",
            "loro",
            "--batch",
            "128",
            "--length",
            "512",
            "--show",
            error="fixed input lengths",
        )

    def test_invalid_options(self):
        for flags, message in (
            ("--beta2 1", "argument --beta2:"),
            ("--beta1 nan", "argument --beta1:"),
            ("--lr inf", "argument --lr:"),
            ("--steps 7 --target-pflops 1", "Use --steps"),
            ("--budget flops --eval-every 3", "--eval-every applies"),
            ("--profile-only --steps 1", "--profile-updates"),
            ("--rank 32", "does not apply"),
            ("--world-size 0", "positive"),
            ("--batch-size 3 --total-batch-size 8", "total batch"),
            ("--method alice --rank 0", "positive"),
            ("--method loro --projection-scale 1", "does not apply"),
            ("--method alice --alice-beta3 1", "argument --alice-beta3:"),
            ("--method full --alice-gamma 1", "does not apply"),
            ("--method vanilla --target-modules q_proj q_proj", "distinct projection"),
            ("--method vanilla --lora-alpha 3 --train-scaling", "cannot be combined"),
            ("--method sltrain --sparse-ratio 1", "sparse-ratio"),
            (
                "--method relora --merge-interval 30 --restart-warmup-steps 30",
                "shorter",
            ),
            ("--method cola --rank 513", "at most 512"),
            ("--eval-pflops 1", "FLOP-budget"),
            ("--method apollo --rank 8 --proj-type full", "invalid choice"),
        ):
            self.cli("train.py", "--show", *flags.split(), error=message)
        self.cli(
            "benchmark.py",
            "serve",
            "--method",
            "full",
            "--beta2",
            "0.95",
            error="do not use an optimizer",
        )
