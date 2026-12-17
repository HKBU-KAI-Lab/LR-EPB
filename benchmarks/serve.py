import hashlib
import math
import statistics
import time
import types

import torch
from torch.nn import functional as F

from para_eff_pt.peft_pretraining.modeling_llama import apply_rotary_pos_emb
from para_eff_pt.peft_pretraining.serving_cache import ServingKVCache

from .memory import tensor_bytes


def request_tpot_ms(total, first, n):
    return (total - first) / (n - 1)


def factors(proj):
    if hasattr(proj, "cola_a"):
        return proj.cola_a, proj.cola_b
    return proj.lora_A.weight.T, proj.lora_B.weight.T * proj._post_lora_scale()


def down(proj, x):
    return proj._inner(x) if hasattr(proj, "cola_a") else proj._inner_lowrank(x)


def up(proj, x):
    if hasattr(proj, "cola_b"):
        if proj.lr_act is not None:
            x = proj.lr_act(x)
        return x @ proj.cola_b
    return proj.lora_B(x) * proj._post_lora_scale()


def absorbed_forward(
    self,
    hidden_states,
    attention_mask=None,
    position_ids=None,
    past_key_value=None,
    output_attentions=False,
    use_cache=False,
):
    b, q, _ = hidden_states.shape
    h = self.num_heads
    d = self.head_dim
    query = self.q_proj(hidden_states).view(b, q, h, d).transpose(1, 2)
    key = self.k_proj(hidden_states).view(b, q, h, d).transpose(1, 2)
    z = down(self.v_proj, hidden_states)
    total = q + (past_key_value[0].shape[2] if past_key_value is not None else 0)
    cos, sin = self.rotary_emb(query, seq_len=total)
    query, key = apply_rotary_pos_emb(query, key, cos, sin, position_ids)
    serving_cache = getattr(self, "serving_cache", None)
    if serving_cache is not None and use_cache:
        key, z = serving_cache.update(key, z, past_key_value)
    elif past_key_value is not None:
        key = torch.cat((past_key_value[0], key), dim=2)
        z = torch.cat((past_key_value[1], z), dim=1)
    cache = (key, z) if use_cache else None
    if q > 1:
        _, vb = factors(self.v_proj)
        values = (z @ vb).view(b, total, h, d).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            query,
            key,
            values,
            attn_mask=attention_mask,
            is_causal=attention_mask is None,
            dropout_p=0,
        )
        result = self.o_proj(attn.transpose(1, 2).reshape(b, q, h * d))
    else:
        score = (query @ key.transpose(-1, -2)) / math.sqrt(d)
        if attention_mask is not None:
            score = score + attention_mask
        weights = F.softmax(score.float(), dim=-1).to(query.dtype)
        context = torch.bmm(weights.squeeze(2), z)
        middle = torch.einsum("bhr,hrs->bs", context, self.vo_product).unsqueeze(1)
        result = up(self.o_proj, middle)
    return result, None, cache


def absorb(model):
    base = getattr(model, "wrapped_model", model)
    for layer in base.model.layers:
        a = layer.self_attn
        if not all(
            hasattr(proj, "cola_a") or hasattr(proj, "lora_A")
            for proj in (a.v_proj, a.o_proj)
        ):
            raise ValueError("Absorbed serving requires factorized v_proj and o_proj")
        _, vb = factors(a.v_proj)
        oa, _ = factors(a.o_proj)
        assert (
            getattr(a.v_proj, "bias", None) is None
            and getattr(a.o_proj, "bias", None) is None
        )
        h, d = a.num_heads, a.head_dim
        gh = torch.stack(
            [vb[:, i * d : (i + 1) * d] @ oa[i * d : (i + 1) * d] for i in range(h)]
        )
        a.register_buffer("vo_product", gh)
        a.forward = types.MethodType(absorbed_forward, a)
    return model


def summary(times):
    return {
        "mean_ms": statistics.mean(times),
        "std_ms": statistics.stdev(times) if len(times) > 1 else 0,
        "n": len(times),
        "samples_ms": times,
    }


def attention_layers(model):
    base = getattr(model, "wrapped_model", model)
    return [layer.self_attn for layer in base.model.layers]


def configure_attention():
    cuda = torch.backends.cuda
    cuda.enable_flash_sdp(False)
    cuda.enable_mem_efficient_sdp(False)
    cuda.enable_cudnn_sdp(False)
    cuda.enable_math_sdp(True)
    cuda.allow_fp16_bf16_reduction_math_sdp(True)
    return {
        "math": cuda.math_sdp_enabled(),
        "flash": cuda.flash_sdp_enabled(),
        "memory_efficient": cuda.mem_efficient_sdp_enabled(),
        "cudnn": cuda.cudnn_sdp_enabled(),
        "bf16_math_reduction": cuda.fp16_bf16_reduction_math_sdp_allowed(),
    }


def prepare(c, weights=None):
    torch.manual_seed(c.get("seed", 42))
    from lrep.model import build
    from lrep.protocol import architecture
    from lrep.options import benchmark_settings

    if weights:
        import json

        from lrep.checkpoints import load_checkpoint

        info = json.loads((weights / "checkpoint.json").read_text())
        if (info["method"], info["size"]) != (c["method"], c["size"]):
            raise ValueError("Checkpoint does not match the selected workload")
        model = load_checkpoint(weights, "cuda", torch.bfloat16)
    else:
        model, _ = build(benchmark_settings(c), "cuda")
    model.eval()
    vocab = architecture(c["size"])["vocab_size"]
    fingerprint = hashlib.sha256()
    for name, p in model.named_parameters():
        fingerprint.update(name.encode())
        fingerprint.update(
            p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        )
    source_sha = fingerprint.hexdigest()
    if c["path"] == "absorbed":
        model = absorb(model)

    torch.manual_seed(1337)
    shape = (c["batch"], c["prefill_length"] + c["output_length"])
    tokens = torch.randint(2, vocab, shape, device="cuda")
    input_sha = hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest()
    return model, tokens, source_sha, input_sha


@torch.inference_mode()
def measure(c, weights=None):
    backend_flags = configure_attention()
    assert backend_flags == {
        "math": True,
        "flash": False,
        "memory_efficient": False,
        "cudnn": False,
        "bf16_math_reduction": True,
    }
    device = {"gpu": torch.cuda.get_device_name()}
    model, tokens, source_sha, input_sha = prepare(c, weights)
    parameter_bytes = tensor_bytes(list(model.parameters()))
    buffer_bytes = tensor_bytes(list(model.buffers()))
    prompt = c["prefill_length"]
    length = c["output_length"]
    cache_capacity = prompt + length - 1
    for layer in attention_layers(model):
        layer.serving_cache = ServingKVCache(
            cache_capacity, 1 if c["path"] == "absorbed" else 2
        )

    def prefill():
        out = model(input_ids=tokens[:, :prompt], use_cache=True)
        next_tok = out.logits[:, -1:].argmax(-1)
        return out.past_key_values, next_tok

    assert length > 1

    def generation_pair():
        torch.cuda.synchronize()
        start = time.perf_counter()
        past, next_tok = prefill()
        torch.cuda.synchronize()
        first = time.perf_counter()
        for i in range(length - 1):
            out = model(
                input_ids=tokens[:, prompt + i : prompt + i + 1],
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            next_tok = out.logits[:, -1:].argmax(-1)
            del out
        torch.cuda.synchronize()
        last = time.perf_counter()
        ttft_ms = (first - start) * 1000
        e2e_ms = (last - start) * 1000
        row = {
            "ttft_ms": ttft_ms,
            "e2e_ms": e2e_ms,
            "tpot_ms": request_tpot_ms(e2e_ms, ttft_ms, length),
        }
        del past, next_tok
        return row

    for _ in range(20):
        result = prefill()
        del result
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ttft = []
    ttft_gpu = []
    for _ in range(100):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        begin.record()
        result = prefill()
        end.record()
        torch.cuda.synchronize()
        ttft.append((time.perf_counter() - start) * 1000)
        ttft_gpu.append(begin.elapsed_time(end))
        del result
    prefill_peak = torch.cuda.max_memory_allocated()
    prefill_reserved = torch.cuda.max_memory_reserved()
    for _ in range(3):
        generation_pair()
    torch.cuda.reset_peak_memory_stats()
    paired = [generation_pair() for _ in range(20)]
    generation_peak = torch.cuda.max_memory_allocated()
    generation_reserved = torch.cuda.max_memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    past, next_tok = prefill()
    torch.cuda.synchronize()
    prefill_peak = max(prefill_peak, torch.cuda.max_memory_allocated())
    prefill_reserved = max(prefill_reserved, torch.cuda.max_memory_reserved())
    torch.cuda.reset_peak_memory_stats()
    for i in range(length - 1):
        out = model(
            input_ids=tokens[:, prompt + i : prompt + i + 1],
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        next_tok = out.logits[:, -1:].argmax(-1)
        del out
    torch.cuda.synchronize()
    decode_peak = torch.cuda.max_memory_allocated()
    decode_reserved = torch.cuda.max_memory_reserved()
    generation_peak = max(generation_peak, prefill_peak, decode_peak)
    generation_reserved = max(generation_reserved, prefill_reserved, decode_reserved)
    kv = tensor_bytes(past)
    assert all(
        k.shape[2] == cache_capacity and k.dtype == v.dtype == torch.bfloat16
        for k, v in past
    )
    stores = [layer.serving_cache.storage for layer in attention_layers(model)]
    assert all(
        view.data_ptr() == buf.data_ptr()
        for pair, store in zip(past, stores)
        for view, buf in zip(pair, store)
    )
    assert (
        kv
        == tensor_bytes(stores)
        == sum(t.numel() * t.element_size() for pair in past for t in pair)
    )
    del past, next_tok
    decode = [x["tpot_ms"] for x in paired]
    e2e = [x["e2e_ms"] for x in paired]

    del stores

    audit = backend_flags
    return {
        "status": "ok",
        "config": c,
        "device": device,
        "source_weights_sha256": source_sha,
        "input_sha256": input_sha,
        "torch_version": torch.__version__,
        "attention_backend_flags": backend_flags,
        "attention_audit": audit,
        "cache_policy": "fixed-capacity per-layer KV buffers; overwrite at each prefill; in-place decode append",
        "cache_capacity_tokens": cache_capacity,
        "ttft": summary(ttft),
        "ttft_gpu": summary(ttft_gpu),
        "ttft_relative_ci95_normal": 1.96
        * statistics.stdev(ttft)
        / math.sqrt(len(ttft))
        / statistics.mean(ttft),
        "tpot": summary(decode),
        "e2e": summary(e2e),
        "paired_request_samples": paired,
        "generation_ttft": summary([x["ttft_ms"] for x in paired]),
        "ttft_protocol": {"warmup": 20, "measure": 100, "adaptive_stopping": False},
        "generation_protocol": {
            "warmup": 3,
            "measure": 20,
            "tpot_definition": "paired (E2E - TTFT) / (output_length - 1)",
            "timing": "synchronized CPU wall time at first/last-token boundaries, no per-token sync",
        },
        "peak_prefill_allocated_bytes": prefill_peak,
        "peak_decode_allocated_bytes": decode_peak,
        "peak_generation_allocated_bytes": generation_peak,
        "kv_cache_bytes": kv,
        "peak_prefill_reserved_bytes": prefill_reserved,
        "peak_decode_reserved_bytes": decode_reserved,
        "peak_generation_reserved_bytes": generation_reserved,
        "parameter_bytes": parameter_bytes,
        "buffer_bytes": buffer_bytes,
        "weights_kind": "checkpoint"
        if weights
        else "deterministic untrained same-weight architecture controls",
        "token_protocol": "identical fixed input IDs across paths; includes argmax cost",
    }
