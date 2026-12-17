import unittest
from collections import Counter
from unittest.mock import Mock

import torch

from benchmarks.training import (
    amortized,
    attention_ops,
    position_refresh,
)
from lrep.flops import (
    Meter,
    counter,
    event,
    expected_ops,
    measured_cost,
    missing_cost,
    period,
    qr,
    solve,
    svd,
)
from lrep.model import build, optimizer
from lrep.options import benchmark_settings
from lrep.protocol import architecture, recipe


class Costs(unittest.TestCase):
    def test_custom_schedules(self):
        from lrep.options import parse_training

        for method, flag in (
            ("galore", "--update-proj-gap"),
            ("alice", "--alice-update-interval"),
            ("loro", "--exact-interval"),
            ("relora", "--merge-interval"),
        ):
            _, a = parse_training(["--method", method, flag, "12", "--rank", "16"])
            self.assertEqual(period(a), 12)
            self.assertEqual(getattr(a, "rank", getattr(a, "alice_rank", None)), 16)

    def test_explicit_flop_target(self):
        from lrep.options import parse_training

        _, a = parse_training(["--method", "full", "--target-pflops", "1.25"])
        self.assertEqual((a.budget, a.max_train_flops), ("flops", 1250000000000000))

    def test_formulas(self):
        x = torch.eye(8)
        for fn, n in [
            (lambda: torch.linalg.qr(x), qr(x.shape)),
            (lambda: torch.linalg.svd(x), svd(x.shape)),
            (lambda: torch.linalg.solve(x, x), solve(x.shape, x.shape)),
        ]:
            with counter() as ctx:
                fn()
            self.assertEqual(ctx.get_total_flops(), n)
        expected = Counter(svd=100, qr=80, solve=60)
        self.assertEqual(
            missing_cost(
                expected,
                {torch.ops.aten._linalg_svd: 100, torch.ops.aten.linalg_qr: 60},
            ),
            dict(qr=20, solve=60),
        )

    def test_alice_dispatch(self):
        block = torch.randn(2, 7, 3)
        gram = block.mT @ block
        reflectors, tau = torch.geqrf(block)
        vectors = torch.randn(2, 7, 2)
        for fn, value in [
            (lambda: torch.linalg.eigh(gram), 216),
            (lambda: torch.geqrf(block), 216),
            (lambda: torch.ormqr(reflectors, tau, vectors), 264),
            (
                lambda: torch.ormqr(
                    reflectors, tau, vectors.mT, left=False, transpose=True
                ),
                264,
            ),
        ]:
            with counter() as ctx:
                fn()
            self.assertEqual(ctx.get_total_flops(), value)

    def test_alice_refresh_branches(self):
        from para_eff_pt.methods.alice import AliceOptimizer

        a = recipe("60m", "alice")
        for leading in (1, 0, 3):
            p = torch.nn.Parameter(torch.zeros(8, 6))
            late = torch.nn.Parameter(torch.zeros_like(p))
            opt = AliceOptimizer(
                [
                    dict(
                        params=[p, late],
                        alice_apply=True,
                        alice_rank=3,
                        alice_leading_basis=leading,
                    )
                ]
            )
            p.grad = torch.randn_like(p)
            with counter() as ctx:
                opt.step()
            self.assertEqual(
                expected_ops(a, opt, "initial_basis"), {"svd": svd(p.shape)}
            )
            opt._global_step = 199
            late.grad = torch.randn_like(late)
            with counter() as ctx:
                opt.step()
            extra = dict(
                eigh=108,
                geqrf=126 if leading == 1 else 0,
                ormqr=156 if leading == 1 else 0,
            )
            self.assertEqual(
                expected_ops(a, opt, "basis"),
                Counter(qr=126, svd=svd(p.shape), **extra),
            )
            details = {}
            raw, corrections = measured_cost(
                ctx, a, opt, 200, "cpu", alice_costs=details
            )
            self.assertEqual(corrections, {})
            self.assertEqual(raw, ctx.get_total_flops() * a.world_size)
            self.assertEqual(details, {k: v * a.world_size for k, v in extra.items()})

    def test_alice_missing_counts(self):
        a = recipe("60m", "alice")
        a.world_size = 4
        p = torch.nn.Parameter(torch.zeros(8, 6))
        p.grad = torch.ones_like(p)
        opt = Mock(
            param_groups=[
                dict(params=[p], alice_apply=True, alice_rank=3, alice_leading_basis=1)
            ],
            basis_initializations=set(),
        )
        ctx = Mock()
        ctx.get_total_flops.return_value = 500
        ctx.get_flop_counts.return_value = {
            "Global": {
                torch.ops.aten.linalg_qr: 126,
                torch.ops.aten._linalg_eigh.default: 60,
                torch.ops.aten.linalg_eigh: 48,
                torch.ops.aten.ormqr: 100,
            }
        }
        detail = {}
        raw, extra = measured_cost(ctx, a, opt, 200, "cpu", alice_costs=detail)
        self.assertEqual(raw, 2000)
        self.assertEqual(extra, {"geqrf": 504, "ormqr": 224})
        self.assertEqual(detail, {"eigh": 432, "geqrf": 504, "ormqr": 624})
        self.assertEqual(measured_cost(ctx, a, opt, 201, "cpu"), (2000, {}))

    def test_alice_report(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from summarize_flops import rows as profile_rows

        a = recipe("60m", "alice")
        a.profile_updates = 200
        meter = Meter(a)
        for step in range(1, 200):
            meter.update(step, 100)
        meter.update(
            200,
            2000,
            {"geqrf": 504, "ormqr": 224},
            alice_costs={"eigh": 432, "geqrf": 504, "ormqr": 624},
        )
        self.assertEqual(meter.total, 199 * 100 + 2000 + 504 + 224)
        data = meter.report()
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "recipe.json").write_text(json.dumps(vars(a)))
            report = root / "flops.json"
            report.write_text(json.dumps(data))
            row = next(profile_rows(root))
            self.assertEqual(row["sampled_alice_eigh_flops"], 432)
            self.assertEqual(row["sampled_alice_geqrf_flops"], 504)
            self.assertEqual(row["sampled_alice_ormqr_flops"], 624)
            self.assertEqual(row["total_flops"], meter.total)
            del data["phases"]["training"]["samples"][-1]["alice_refresh_flops"]
            report.write_text(json.dumps(data))
            self.assertIsNone(next(profile_rows(root))["sampled_alice_eigh_flops"])

    def test_window(self):
        a = recipe("60m", "galore")
        meter = Meter(a)
        for step in range(1, 502):
            samples = 110 if event(a, step) == "projection" else 100
            meter.update(step, samples if meter.should_profile(step) else None)
        phase = meter.report()["phases"]["training"]
        self.assertEqual(phase["periodic_samples"], 3)
        self.assertEqual(phase["ordinary_flops"], 100)
        self.assertEqual(phase["periodic_increment_flops"], 10)
        self.assertAlmostEqual(phase["amortized_increment_flops"], 0.05)
        self.assertEqual(meter.total, 50030 * 501 // 500)

    def test_projection_and_exact_events(self):
        cfg = dict(
            architecture("60m"),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            vocab_size=300,
        )
        ids = torch.randint(1, 300, (2, 8))
        for name in ("galore", "fira", "golore", "apollo", "loro", "alice"):
            with self.subTest(method=name):
                a = recipe("60m", name)
                a.rank = a.alice_rank = 16
                a.alice_leading_basis = 4
                m, method = build(a, dtype=torch.float32, config=cfg)
                opt = optimizer(m, method, a)
                m(input_ids=ids, labels=ids).loss.backward()
                opt.step()
                index = position_refresh(opt, a)
                self.assertNotEqual(event(a, index + 1), "ordinary")
                opt.zero_grad()
                with counter() as ctx:
                    m(input_ids=ids, labels=ids).loss.backward()
                    opt.step()
                raw, corrections = measured_cost(
                    ctx, a, opt, index + 1, torch.device("cpu")
                )
                self.assertEqual(raw, ctx.get_total_flops() * a.world_size)
                if name == "apollo":
                    self.assertEqual(corrections, dict(projector_scale=7 * 64 * 16))
                    a.world_size = 4
                    _, parallel = measured_cost(
                        ctx, a, opt, index + 1, torch.device("cpu")
                    )
                    self.assertEqual(parallel, dict(projector_scale=7 * 64 * 16 * 4))
                else:
                    self.assertEqual(corrections, {})
                self.assertEqual(event(a, index + 2), "ordinary")
                self.assertEqual(period(a), 500 if name == "loro" else 200)

    def test_backend(self):
        x = torch.randn(1, 2, 8, 16)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            keys = attention_ops(
                lambda: torch.nn.functional.scaled_dot_product_attention(x, x, x),
                "math",
            )
        self.assertTrue(keys)


class Efficiency(unittest.TestCase):
    def test_full_optimizer(self):
        for kind in ("throughput", "memory"):
            for size in ("60m", "130m", "350m", "1b"):
                c = dict(kind=kind, method="full", size=size, length=256)
                a = benchmark_settings(c)
                self.assertEqual((a.beta1, a.beta2), (0.9, 0.95))
                custom = benchmark_settings(
                    dict(c, options=dict(beta1=0.8, beta2=0.97, lr=0.0007))
                )
                with torch.device("meta"):
                    model, method = build(custom, device="meta")
                opt = optimizer(model, method, custom)
                for group in opt.param_groups:
                    self.assertEqual(group["betas"], (0.8, 0.97))
                    self.assertEqual(group["lr"], 0.0007)

    def test_custom_refresh_windows(self):
        from benchmarks.training import timing_window

        for cadence in (1, 2, 5, 12, 32, 100, 150):
            warm, blocks, n, cycles = timing_window(cadence, False)
            self.assertTrue(cycles)
            self.assertEqual(n % cadence, 0)
        self.assertEqual(timing_window(200, False), (25, 1, 125, False))
        self.assertEqual(timing_window(200, True), (4, 3, 4, False))

    def test_timing(self):
        self.assertAlmostEqual(amortized(1, 10, 200), 1.05)
        c = dict(
            kind="throughput",
            size="130m",
            method="loro",
            length=384,
            batch=7,
            accumulation=1,
        )
        a = benchmark_settings(c)
        self.assertEqual(
            (a.batch_size, a.gradient_accumulation, a.total_batch_size), (7, 1, 7)
        )
        self.assertEqual(period(a), 500)
        a = benchmark_settings(dict(c, options={"exact_interval": 19}))
        self.assertEqual(period(a), 19)

    def test_cache_costs(self):
        from benchmarks.decode import geometry

        direct = geometry(24, 128, 640, 32, 64, None)
        absorbed = geometry(24, 128, 640, 32, 64, 512)
        self.assertEqual(direct["cache_bytes"], 15 * 2**30)
        self.assertEqual(direct["cache_bytes"] / absorbed["cache_bytes"], 1.6)
        self.assertEqual(
            absorbed["value_aggregation_flops"] / direct["value_aggregation_flops"], 8
        )
