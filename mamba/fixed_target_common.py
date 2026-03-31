import os
import json
import math
import time
import random
from typing import Dict, Any, List

import torch
from transformers import AutoTokenizer

try:
    from transformers import MambaForCausalLM
    _HAS_MAMBA_CLASS = True
except Exception:
    from transformers import AutoModelForCausalLM
    _HAS_MAMBA_CLASS = False


MODEL_ID = "state-spaces/mamba-370m-hf"
TARGET_LEN = 128
PAD_MULTIPLE = 16


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device():
    return "cpu"


def sync_device(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        try:
            torch.mps.synchronize()
        except Exception:
            pass


def load_model_and_tokenizer(model_id: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float32

    if _HAS_MAMBA_CLASS:
        model = MambaForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
        )

    model.to(device)
    model.eval()
    return tokenizer, model


def read_text_file(text_file: str) -> str:
    with open(text_file, "r", encoding="utf-8") as f:
        return f.read()


def pad_to_multiple(ids: List[int], multiple: int, pad_id: int):
    n = len(ids)
    padded_len = ((n + multiple - 1) // multiple) * multiple
    pad_len = padded_len - n
    return ids + [pad_id] * pad_len, pad_len


def make_attention_mask(real_len: int, padded_len: int, device: str):
    return torch.tensor(
        ([1] * real_len) + ([0] * (padded_len - real_len)),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)


def build_example_from_text(tokenizer, text: str, context_len: int, target_len: int):
    token_ids = tokenizer.encode(text, add_special_tokens=False)

    needed = context_len + target_len
    if len(token_ids) < needed:
        raise ValueError(
            f"input tokens not enough"
        )

    target_ids = token_ids[-target_len:]
    context_ids = token_ids[-(context_len + target_len):-target_len]
    full_ids = context_ids + target_ids

    return {
        "token_count": len(token_ids),
        "context_ids": context_ids,
        "target_ids": target_ids,
        "full_ids": full_ids,
    }


def preview_text(tokenizer, ids: List[int], max_chars: int = 200) -> str:
    text = tokenizer.decode(ids, skip_special_tokens=True).replace("\n", " ")
    if len(text) > max_chars:
        return text[:max_chars] + "..."
    return text


@torch.no_grad()
def compute_target_loss_and_ppl(
    model,
    full_ids: List[int],
    context_len: int,
    device: str,
    pad_id: int,
):
    padded_ids, pad_len = pad_to_multiple(full_ids, multiple=PAD_MULTIPLE, pad_id=pad_id)

    labels = ([-100] * context_len) + full_ids[context_len:]
    labels = labels + ([-100] * pad_len)

    input_ids = torch.tensor(padded_ids, dtype=torch.long, device=device).unsqueeze(0)
    labels = torch.tensor(labels, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = make_attention_mask(len(full_ids), len(padded_ids), device)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    loss = outputs.loss.detach().float().item()
    ppl = math.exp(loss)

    return {
        "target_avg_loss": loss,
        "target_perplexity": ppl,
        "tokens_scored": len(full_ids) - context_len,
        "padded_total_len": len(padded_ids),
        "pad_len": pad_len,
    }


@torch.no_grad()
def measure_prefill_latency(
    model,
    context_ids: List[int],
    device: str,
    pad_id: int,
    num_warmups: int = 2,
    num_repeats: int = 5,
):
    padded_context_ids, _ = pad_to_multiple(
        context_ids, multiple=PAD_MULTIPLE, pad_id=pad_id
    )
    x = torch.tensor(padded_context_ids, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = make_attention_mask(len(context_ids), len(padded_context_ids), device)

    for _ in range(num_warmups):
        _ = model(input_ids=x, attention_mask=attention_mask, use_cache=False)
        sync_device(device)

    times = []
    for _ in range(num_repeats):
        sync_device(device)
        t0 = time.perf_counter()
        _ = model(input_ids=x, attention_mask=attention_mask, use_cache=False)
        sync_device(device)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    avg_sec = sum(times) / len(times)

    return {
        "prefill_repeats_sec": times,
        "prefill_latency_sec": avg_sec,
        "prefill_latency_ms": avg_sec * 1000.0,
        "prefill_latency_ms_per_token": avg_sec * 1000.0 / len(context_ids),
        "prefill_padded_len": len(padded_context_ids),
    }


@torch.no_grad()
def measure_decode_latency_generate(
    model,
    tokenizer,
    context_ids: List[int],
    device: str,
    pad_id: int,
    max_new_tokens: int = 128,
    num_warmups: int = 1,
    num_repeats: int = 3,
):
    
    padded_context_ids, _ = pad_to_multiple(
        context_ids, multiple=PAD_MULTIPLE, pad_id=pad_id
    )
    x = torch.tensor(padded_context_ids, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = make_attention_mask(len(context_ids), len(padded_context_ids), device)

    for _ in range(num_warmups):
        _ = model.generate(
            input_ids=x,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        sync_device(device)

    total_times = []
    generated_texts = []
    generated_token_counts = []

    for _ in range(num_repeats):
        sync_device(device)
        t0 = time.perf_counter()
        out = model.generate(
            input_ids=x,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        sync_device(device)
        t1 = time.perf_counter()

        total_times.append(t1 - t0)

        out_ids = out[0].tolist()
        generated_ids = out_ids[len(padded_context_ids):]
        generated_texts.append(tokenizer.decode(generated_ids, skip_special_tokens=True))
        generated_token_counts.append(len(generated_ids))

    avg_total_sec = sum(total_times) / len(total_times)
    avg_generated_tokens = sum(generated_token_counts) / len(generated_token_counts)
    sample_generated_text = generated_texts[0] if generated_texts else ""

    return {
        "decode_mode": "generate",
        "decode_repeats_total_sec": total_times,
        "decode_latency_total_sec_for_target": avg_total_sec,
        "decode_latency_total_ms_for_target": avg_total_sec * 1000.0,
        "decode_latency_sec_per_token": avg_total_sec / avg_generated_tokens if avg_generated_tokens > 0 else float("inf"),
        "decode_latency_ms_per_token": (avg_total_sec * 1000.0) / avg_generated_tokens if avg_generated_tokens > 0 else float("inf"),
        "decode_tokens": avg_generated_tokens,
        "generated_text_preview": sample_generated_text[:500],
    }


def run_single_context_experiment(
    text_file: str,
    context_len: int,
    output_json: str,
    model_id: str = MODEL_ID,
    target_len: int = TARGET_LEN,
    seed: int = 42,
    num_prefill_warmups: int = 2,
    num_prefill_repeats: int = 5,
    num_decode_warmups: int = 1,
    num_decode_repeats: int = 3,
):
    set_seed(seed)
    device = choose_device()

    tokenizer, model = load_model_and_tokenizer(model_id, device)
    raw_text = read_text_file(text_file)

    example = build_example_from_text(
        tokenizer=tokenizer,
        text=raw_text,
        context_len=context_len,
        target_len=target_len,
    )

    context_ids = example["context_ids"]
    target_ids = example["target_ids"]
    full_ids = example["full_ids"]

    print(f"[Info] device = {device}")
    print(f"[Info] model_id = {model_id}")
    print(f"[Info] text_file = {text_file}")
    print(f"[Info] total_text_tokens = {example['token_count']}")
    print(f"[Info] context_len = {context_len}")
    print(f"[Info] target_len = {target_len}")

    prefill_stats = measure_prefill_latency(
        model=model,
        context_ids=context_ids,
        device=device,
        pad_id=tokenizer.pad_token_id,
        num_warmups=num_prefill_warmups,
        num_repeats=num_prefill_repeats,
    )

    acc_stats = compute_target_loss_and_ppl(
        model=model,
        full_ids=full_ids,
        context_len=context_len,
        device=device,
        pad_id=tokenizer.pad_token_id,
    )

    decode_stats = measure_decode_latency_generate(
        model=model,
        tokenizer=tokenizer,
        context_ids=context_ids,
        device=device,
        pad_id=tokenizer.pad_token_id,
        max_new_tokens=target_len,
        num_warmups=num_decode_warmups,
        num_repeats=num_decode_repeats,
    )

    result: Dict[str, Any] = {
        "model_id": model_id,
        "text_file": text_file,
        "device": device,
        "seed": seed,
        "context_len": context_len,
        "target_len": target_len,
        "total_text_tokens": example["token_count"],
        "context_preview": preview_text(tokenizer, context_ids),
        "target_preview": preview_text(tokenizer, target_ids),
        **prefill_stats,
        **acc_stats,
        **decode_stats,
    }

    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\nResult")
    print(f"target_avg_loss: {result['target_avg_loss']}")
    print(f"target_perplexity: {result['target_perplexity']}")
    print(f"prefill_latency_ms: {result['prefill_latency_ms']}")
    print(f"prefill_latency_ms_per_token: {result['prefill_latency_ms_per_token']}")
    print(f"decode_latency_total_ms_for_target: {result['decode_latency_total_ms_for_target']}")
    print(f"decode_latency_ms_per_token: {result['decode_latency_ms_per_token']}")
    print(f"decode_tokens: {result['decode_tokens']}")
    print(f"padded_total_len: {result['padded_total_len']}")
    print(f"pad_len: {result['pad_len']}")
    print("\nGenerated Text Preview")
    print(result["generated_text_preview"])
    print(f"\n[Saved] {output_json}")