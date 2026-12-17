import unittest

import torch

from benchmarks.serve import absorb
from lrep.flops import counter
from lrep.model import build, optimizer
from lrep.protocol import METHODS, architecture, recipe


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        cls.ids = torch.randint(2, 300, (2, 12))
        cls.config = architecture("60m")
        cls.config.update(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            vocab_size=300,
        )

    def make(self, name, mode="base"):
        a = recipe("60m", name, systems=True)
        a.rank = a.alice_rank = 32
        a.alice_leading_basis = 8
        model, method = build(
            a, dtype=torch.float32, config=self.config, checkpoint=mode
        )
        return a, model, method

    def test_loro_projection_pairs(self):
        from para_eff_pt.utils.strict_structure_ac import projection_paths

        for mode in ("base", "gcp", "ac"):
            with self.subTest(mode=mode):
                args = recipe("60m", "loro", rank=16, exact_interval=2)
                model, method = build(
                    args, dtype=torch.float32, config=self.config, checkpoint=mode
                )
                opt = optimizer(model, method, args)
                (group,) = [g for g in opt.param_groups if g.get("is_loro")]
                params = group["params"]
                actual = [
                    (id(a), id(b))
                    for a, b in zip(params[::2], params[1::2], strict=True)
                ]
                expected = []
                count = self.config["num_hidden_layers"]
                for i in range(count):
                    for block, names in (
                        ("self_attn", ("q", "k", "v", "o")),
                        ("mlp", ("gate", "up", "down")),
                    ):
                        for name in names:
                            path = f"{block}.{name}_proj"
                            if mode == "ac":
                                a, b = [
                                    model.wrapped_model.get_parameter(key)
                                    for key in projection_paths(i, count)[path]
                                ]
                            else:
                                layer = model.model.layers[i].get_submodule(path)
                                a, b = layer.lora_A.weight, layer.lora_B.weight
                            expected.append((id(a), id(b)))
                self.assertCountEqual(actual, expected)
                self.assertCountEqual(
                    [id(p) for g in opt.param_groups for p in g["params"]],
                    [id(p) for p in model.parameters() if p.requires_grad],
                )
                self.assertEqual(
                    group["lr_scaler"], args.rank / self.config["hidden_size"]
                )

    def test_loro_output_update(self):
        from para_eff_pt.utils.strict_structure_ac import projection_paths

        args = recipe("60m", "loro", rank=16, exact_interval=2)
        results = []
        for mode in ("base", "ac"):
            torch.manual_seed(71)
            model, method = build(
                args, dtype=torch.float32, config=self.config, checkpoint=mode
            )
            opt = optimizer(model, method, args)
            if mode == "ac":
                paths = projection_paths(0, self.config["num_hidden_layers"])[
                    "self_attn.o_proj"
                ]
                a, b = [model.wrapped_model.get_parameter(k) for k in paths]
            else:
                layer = model.model.layers[0].self_attn.o_proj
                a, b = layer.lora_A.weight, layer.lora_B.weight
            values = []
            for step in range(2):
                for index, p in enumerate((a, b)):
                    x = p if mode == "ac" else p.T
                    grad = torch.arange(x.numel(), dtype=x.dtype).reshape_as(x)
                    grad = torch.sin(grad + step + index)
                    p.grad = grad if mode == "ac" else grad.T.contiguous()
                before = a.detach().clone()
                opt.step()
                self.assertEqual(opt.is_exact, step == 1)
                self.assertFalse(torch.equal(a, before))
                product = b.T @ a.T if mode == "ac" else b @ a
                values.append(product.detach())
            results.append(values)
        torch.testing.assert_close(results[0], results[1])

    def test_updates(self):
        for mode, names in [
            ("base", METHODS),
            ("gcp", ["full", "loro"]),
            ("ac", ["vanilla", "loro", "cola"]),
        ]:
            for name in names:
                with self.subTest(name=name, mode=mode):
                    a, model, method = self.make(name, mode)
                    opt = optimizer(model, method, a)
                    method.on_step_begin(0, model, args=a, optimizer=opt)
                    with counter() as flops:
                        loss = model(
                            input_ids=self.ids, labels=self.ids, use_cache=False
                        ).loss
                        loss.backward()
                        opt.step()
                        method.on_step_end(
                            1, model, optimizer=opt, scheduler=None, args=a
                        )
                    self.assertTrue(torch.isfinite(loss))
                    self.assertGreater(flops.get_total_flops(), 0)
                    self.assertTrue(
                        all(torch.isfinite(p).all() for p in model.parameters())
                    )

    @torch.inference_mode()
    def test_cached_decode(self):
        for name in ["vanilla", "cola", "loro"]:
            with self.subTest(name=name):
                _, model, _ = self.make(name)
                model.eval()

                def decode():
                    out = model(input_ids=self.ids, use_cache=True)
                    return model(
                        input_ids=self.ids[:, :1],
                        past_key_values=out.past_key_values,
                        use_cache=True,
                    ).logits

                direct = decode()
                absorb(model)
                torch.testing.assert_close(decode(), direct, atol=1e-5, rtol=1e-4)

    def test_linalg(self):
        t = torch.eye(8)
        for op in (
            torch.linalg.svd,
            torch.linalg.qr,
            lambda x: torch.linalg.solve(x, x),
        ):
            with counter() as f:
                op(t)
            self.assertGreater(f.get_total_flops(), 0)

    def test_integrity(self):
        from tempfile import TemporaryDirectory

        from lrep.checkpoints import load_checkpoint, save

        a, model, _ = self.make("full")
        with TemporaryDirectory() as d:
            p = save(model, a, d, 10000)
            (p / "model.safetensors").write_bytes(b"incomplete")
            self.assertRaisesRegex(ValueError, "SHA-256", load_checkpoint, p)
