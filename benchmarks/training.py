import time
from statistics import mean, median

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from lrep.flops import period as cadence
from lrep.model import build, optimizer
from lrep.options import benchmark_settings, optimizer_settings

from .memory import optimizer_state_bytes, storage_summary, tensor_bytes


def position_refresh(opt, a):
    k = cadence(a)
    if a.method == "alice":
        opt._global_step = k - 1
        return k - 1
    if a.method == "loro":
        opt.n_step = k - 1
        return k - 1
    if a.method != "relora":
        for g in opt.param_groups:
            if "rank" in g:
                for p in g["params"]:
                    opt.state[p]["step"] = k
    return k


def timing_window(period, short_window):
    warm, blocks, n = (4, 3, 4) if short_window else (25, 1, 125)
    cycles = bool(period and period <= warm + blocks * n)
    if cycles:
        n = ((n + period - 1) // period) * period
    return warm, blocks, n, cycles


def amortized(regular, increment, period):
    return regular + increment / period if period else regular


class PhaseTimer:
    def __init__(self):
        self.events = []

    def start(self):
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        self.last = start

    def mark(self, name):
        stop = torch.cuda.Event(enable_timing=True)
        stop.record()
        self.events.append((name, self.last, stop))
        self.last = stop

    def result(self):
        torch.cuda.synchronize()
        times = {}
        for name, start, end in self.events:
            times[name] = times.get(name, 0) + start.elapsed_time(end)
        return times


def attention_ops(fn, backend):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as trace:
        fn()
    keys = sorted(
        {item.key for item in trace.key_averages() if "scaled_dot_product" in item.key}
    )
    expected = "_scaled_dot_product_" + (
        "attention_math" if backend == "math" else "flash_attention"
    )
    if not any(expected in key for key in keys):
        raise RuntimeError(f"Could not verify {backend} SDPA in {keys}")
    return keys


def measure(c):
    if (
        c["backend"] == "flash"
        and not torch.backends.cuda.is_flash_attention_available()
    ):
        raise RuntimeError(
            "Flash SDPA requires a PyTorch build with Flash Attention support"
        )
    a = benchmark_settings(c)
    short_window = c.get("short_window", False)
    profile_components = c["kind"] == "memory"
    b, ga = a.batch_size, a.gradient_accumulation
    torch.manual_seed(42)
    model, method = build(a, "cuda", checkpoint=c["checkpoint"])
    model.train()
    opt = optimizer(model, method, a)
    x = torch.randint(2, 32000, (b, c["length"]), device="cuda")
    components = dict(
        weights=tensor_bytes(list(model.parameters())),
        gradients=0,
        optimizer=0,
        activations=0,
        other=0,
    )

    def update(t, profile=False, timer=None):
        nonlocal opt
        if timer:
            timer.start()
        change = method.on_step_begin(t, model, args=a, optimizer=opt)
        if change:
            opt = change["optimizer"]
        opt.zero_grad(set_to_none=True)
        if timer:
            timer.mark("setup")
        if profile:
            components["optimizer"] = max(
                components["optimizer"], optimizer_state_bytes(opt)
            )
            residual = (
                torch.cuda.memory_allocated()
                - components["optimizer"]
                - components["weights"]
            )
            components["other"] = max(components["other"], residual)
        for j in range(ga):
            if profile:
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
            loss = model(input_ids=x, labels=x, use_cache=False).loss / ga
            if timer:
                timer.mark("forward")
            if profile:
                components["activations"] = max(
                    components["activations"],
                    torch.cuda.max_memory_allocated() - before,
                )
            loss.backward()
            if timer:
                timer.mark("backward")
        if profile:
            components["gradients"] = max(
                components["gradients"],
                tensor_bytes([p.grad for p in model.parameters()]),
            )
        if a.grad_clipping:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clipping)
        opt.step()
        method.on_step_end(t + 1, model, optimizer=opt, scheduler=None, args=a)
        if timer:
            timer.mark("optimizer_and_clipping")
        return loss.detach()

    def timed(start, n):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for t in range(start, start + n):
            last = update(t)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        if not torch.isfinite(last):
            raise ArithmeticError("Nonfinite update")
        return elapsed

    def phases(t):
        timer = PhaseTimer()
        update(t, timer=timer)
        return timer.result()

    backend = SDPBackend.MATH if c["backend"] == "math" else SDPBackend.FLASH_ATTENTION
    period = cadence(a)
    warm, blocks, n, cycles = timing_window(period, short_window)
    pairs = []
    refresh_phase = None
    with sdpa_kernel(backend):
        for t in range(warm):
            update(t)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = [timed(warm + i * n, n) for i in range(blocks)]
        regular = mean(times) / n
        position = warm + blocks * n
        if period and not cycles:
            if short_window:
                for i in range(2):
                    normal = timed(position, 1)
                    event = position_refresh(opt, a)
                    first = timed(event, 1)
                    second = timed(event + 1, 1)
                    pairs.append(
                        dict(
                            normal=normal,
                            refresh=first,
                            following=second,
                            pair=first + second,
                            extra=first + second - 2 * normal,
                        )
                    )
                    position = event + 2
            else:
                event = period - 1 if a.method in ("alice", "loro") else period
                if a.method != "relora":
                    for t in range(position, event):
                        update(t)
                pair = timed(event, 2)
                pairs.append(dict(normal=regular, pair=pair, extra=pair - 2 * regular))
                position = event + 2
        increment = mean(r["extra"] for r in pairs) if pairs else 0.0
        seconds = amortized(regular, increment, period)
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        samples = [phases(position + i) for i in range(3)]
        regular_phases = {name: median(s[name] for s in samples) for name in samples[0]}
        storage = storage_summary(model, opt)
        if profile_components:
            for t in range(position + 3, position + 6):
                update(t, profile=True)
        if period:
            refresh_phase = phases(position_refresh(opt, a))
        opt.zero_grad(set_to_none=True)
        ops = attention_ops(
            lambda: model(input_ids=x, labels=x, use_cache=False).loss, c["backend"]
        )
    return dict(
        settings=optimizer_settings(a),
        config=c,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        microbatch=b,
        accumulation=ga,
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        rank=getattr(a, "rank", getattr(a, "alice_rank", None)),
        warmup_updates=warm,
        regular_updates=blocks * n,
        mean_seconds=seconds,
        tokens_per_update=b * ga * c["length"],
        tokens_per_second=b * ga * c["length"] / seconds,
        regular_seconds=regular,
        regular_blocks_seconds=times,
        refresh_pair_seconds=mean(r["pair"] for r in pairs) if pairs else None,
        refresh_samples_seconds=pairs,
        period=period,
        refresh_amortized_ms=1000 * increment / period if pairs else None,
        measured_full_cycles=cycles,
        regular_phase_gpu_ms=regular_phases,
        regular_phase_samples_ms=samples,
        refresh_phase_gpu_ms=refresh_phase,
        attention_operators=ops,
        storage_bytes=storage,
        peak_allocated_gib=allocated / 2**30,
        peak_reserved_gib=reserved / 2**30,
        components_bytes=components if profile_components else None,
    )
