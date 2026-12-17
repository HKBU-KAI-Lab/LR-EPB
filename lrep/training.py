import json
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .checkpoints import save
from .data import perplexity
from .flops import Meter, counter, measured_cost
from .model import optimizer
from .protocol import multiplier, progress


def fit(a, model, method, source, ids, device, out, *, profile_only=False):
    rank = dist.get_rank()
    device_ids = [device.index] if device.type == "cuda" else None
    if dist.get_world_size() != a.world_size:
        raise ValueError("Unexpected world size")
    model.train()
    opt = optimizer(model, method, a)
    ddp = DDP(model, device_ids=device_ids, broadcast_buffers=False)
    meter = Meter(a, model)
    step = 0
    profile = a.profile_updates
    last_evaluation = 0
    factor = 0.0

    def report():
        target = Path(out) / "flops.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(meter.report(), indent=2) + "\n")
        tmp.replace(target)

    def evaluate_step():
        nonlocal last_evaluation
        if last_evaluation == step:
            return
        row = dict(
            updates=step,
            flops=meter.total,
            tokens=step * a.total_batch_size * a.max_length,
            lr=a.lr * factor,
            **perplexity(model, ids, a.batch_size, device),
        )
        if rank == 0:
            report()
            print(json.dumps(row), flush=True)
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
        last_evaluation = step

    def save_step(*, snapshot=False):
        if rank == 0:
            save(model, a, out, step, measured_flops=meter.total, snapshot=snapshot)
        dist.barrier()

    while (used := progress(a, step, meter.total)) < 1:
        data = [next(source, None) for _ in range(a.gradient_accumulation)]
        valid = torch.tensor(
            int(all(x is not None and len(x) == a.batch_size for x in data)),
            device=device,
        )
        dist.all_reduce(valid, op=dist.ReduceOp.MIN)
        if not valid.item():
            if not step:
                raise RuntimeError("Training stream contains no complete global batch")
            break
        if not profile_only and step and a.save_every and step % a.save_every == 0:
            save_step(snapshot=True)
        ctx = counter() if meter.should_profile(step + 1) else nullcontext()
        change = method.on_step_begin(
            step, model, args=a, optimizer=opt, cumulative_flops=meter.total
        )
        if change:
            opt = change["optimizer"]
            if a.method == "relora" and step == a.relora_full_rank_steps:
                del ddp
                ddp = DDP(model, device_ids=device_ids, broadcast_buffers=False)
        with ctx:
            factor = multiplier(a, step, used)
            for g in opt.param_groups:
                g["lr"] = g.setdefault("initial_lr", g["lr"]) * factor
            opt.zero_grad(set_to_none=True)
            losses = []
            for i, x in enumerate(data):
                x = x.to(device)
                mask = x.ne(0)
                with ddp.no_sync() if i + 1 < len(data) else nullcontext():
                    loss = ddp(
                        input_ids=x,
                        labels=x.masked_fill(~mask, -100),
                        attention_mask=mask,
                        use_cache=False,
                    ).loss
                    losses.append(loss.detach())
                    (loss / len(data)).backward()
            if not torch.isfinite(torch.stack(losses)).all():
                raise ArithmeticError(f"Nonfinite loss at update {step + 1}")
            if a.grad_clipping:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clipping)
            opt.step()
            method.on_step_end(step + 1, model, optimizer=opt, scheduler=None, args=a)
        step += 1
        alice_costs = {}
        raw, extras = (
            measured_cost(
                ctx, a, opt, step, device, distributed=True, alice_costs=alice_costs
            )
            if meter.should_profile(step)
            else (None, None)
        )
        due = meter.update(step, raw, extras, alice_costs=alice_costs)
        if profile_only:
            if rank == 0 and (step == profile or step == meter.warm + profile):
                report()
            if step >= meter.warm + profile:
                return
            continue
        done = progress(a, step, meter.total) >= 1
        if rank == 0 and (step == profile or step == meter.warm + profile):
            report()
        if done or (due if a.max_train_flops else step % a.eval_every == 0):
            evaluate_step()
    if profile_only:
        if rank == 0:
            report()
        raise RuntimeError(
            "Training data or budget ended before profiling was complete"
        )
    evaluate_step()
    save_step()
