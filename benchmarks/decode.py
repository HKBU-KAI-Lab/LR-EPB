import time

import torch
from torch.profiler import ProfilerActivity, profile

from para_eff_pt.peft_pretraining.serving_cache import ServingKVCache

from .serve import attention_layers, configure_attention, prepare, summary


def geometry(layers, batch, length, heads, dim, rank):
    width = heads * dim
    value_width = rank or width
    return dict(
        cache_bytes=2 * layers * batch * length * (width + value_width),
        value_aggregation_flops=2 * layers * batch * heads * length * (rank or dim),
    )


def samples(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(20):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return summary(times)


def kernel_profile(decode, kv_shape):
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True
    ) as trace:
        decode()
        torch.cuda.synchronize()
    copies = [
        op
        for op in trace.events()
        if op.name == "aten::_to_copy"
        and op.input_shapes
        and list(op.input_shapes[0]) == list(kv_shape)
    ]
    available = any(
        op.device_type == torch.autograd.DeviceType.CUDA for op in trace.events()
    )
    return dict(
        cache_shape_copies=len(copies),
        cuda_trace_available=available,
        copy_device_ms=sum(op.device_time_total for op in copies) / 1000
        if available
        else None,
        sdpa_ops=sorted(
            {op.key for op in trace.key_averages() if "scaled_dot_product" in op.key}
        ),
    )


@torch.inference_mode()
def measure(c, weights=None):
    configure_attention()
    model, x, weight_digest, input_digest = prepare(c, weights)
    layers = attention_layers(model)
    absorbed = c["path"] == "absorbed"
    length = c["prefill_length"] + 1
    dim = 1 if absorbed else 2
    for layer in layers:
        layer.serving_cache = ServingKVCache(length, dim)
    prefix = model(input_ids=x[:, :-2], use_cache=True).past_key_values

    def decode():
        return model(
            input_ids=x[:, -2:-1], past_key_values=prefix, use_cache=True
        ).logits.argmax(-1)

    layer = layers[0]
    sizes = geometry(
        len(layers),
        c["batch"],
        length,
        layer.num_heads,
        layer.head_dim,
        prefix[0][1].shape[-1] if absorbed else None,
    )
    stores = [layer.serving_cache.storage for layer in layers]
    allocated = sum(t.numel() * t.element_size() for pair in stores for t in pair)
    if allocated != sizes["cache_bytes"]:
        raise ValueError("Cache shape differs from analytical storage")
    shape = stores[0][0].shape
    controls = {}
    for reduced in (True,) if absorbed else (True, False):
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(reduced)
        timing = samples(decode)
        controls["bf16" if reduced else "fp32"] = dict(
            timing=timing, **kernel_profile(decode, shape)
        )
    configure_attention()
    additions = [
        (k[:, :, -1:].clone(), v.narrow(dim, length - 1, 1).clone()) for k, v in stores
    ]

    def inplace():
        return [
            layer.serving_cache.update(k, v, old)
            for layer, (k, v), old in zip(layers, additions, prefix)
        ]

    def concatenate():
        return [
            (torch.cat((old[0], k), dim=2), torch.cat((old[1], v), dim=dim))
            for old, (k, v) in zip(prefix, additions)
        ]

    append = {"preallocated": samples(inplace), "concatenate": samples(concatenate)}
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    previous = concatenate()
    retained = torch.cuda.memory_allocated() - before
    del previous
    metrics = dict(
        **sizes,
        retained_request_bytes=retained,
        preallocated_append_ms=append["preallocated"]["mean_ms"],
        concatenate_append_ms=append["concatenate"]["mean_ms"],
    )
    for name, result in controls.items():
        metrics[name + "_decode_ms"] = result["timing"]["mean_ms"]
        metrics[name + "_copy_ms"] = result["copy_device_ms"]
        metrics[name + "_cache_shape_copies"] = result["cache_shape_copies"]
    return dict(
        config=c,
        metrics=metrics,
        append=append,
        controls=controls,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        source_weights_sha256=weight_digest,
        input_sha256=input_digest,
    )
