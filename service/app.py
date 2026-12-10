"""Cascade service: the small model answers; on escalation the big model takes over, either from the
mapped KV cache (plus an exact prefix computed by the big model) or from a full re-prefill.

Run from the repo root (the folder that contains kvx/):
  SRC_MODEL=Qwen/Qwen3-0.6B TGT_MODEL=Qwen/Qwen3-4B MAPPER_PATH=runs/q06_4b/s2l_k4.pt \
  uvicorn service.app:app --host 0.0.0.0 --port 8000

Escalation is decided by the caller (`escalate` in the request), so mapped and re-prefill handoffs
can be compared on identical requests. One GPU, so requests are processed one at a time.
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from kvx.common import cache_layers, load_model, load_tokenizer, make_cache, pick_device, prefill, sync
from kvx.mapper import KVMapper, map_with_exact_prefix
from kvx.specdec import ar_generate

SRC_MODEL = os.environ.get("SRC_MODEL", "Qwen/Qwen3-0.6B")
TGT_MODEL = os.environ.get("TGT_MODEL", "Qwen/Qwen3-4B")
MAPPER_PATH = os.environ.get("MAPPER_PATH", "runs/q06_4b/s2l_k4.pt")
DTYPE = os.environ.get("DTYPE", "bf16")
EXACT_PREFIX = int(os.environ.get("EXACT_PREFIX", "16"))
MAX_PROMPT_TOKENS = int(os.environ.get("MAX_PROMPT_TOKENS", "8192"))

S: dict = {}
LOCK = threading.Lock()  # one request on the GPU at a time


@asynccontextmanager
async def lifespan(app):
    dev = pick_device(os.environ.get("DEVICE"))
    wdt = torch.bfloat16 if DTYPE == "bf16" else torch.float32
    S["dev"] = dev
    S["tok"] = load_tokenizer(TGT_MODEL)
    S["src"] = load_model(SRC_MODEL, dev, DTYPE)
    S["tgt"] = load_model(TGT_MODEL, dev, DTYPE)
    S["mapper"] = KVMapper.load(MAPPER_PATH, dev, wdt)
    tok = S["tok"]
    eos = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int):
        eos.add(im_end)
    S["eos"] = eos
    # warm-up: first CUDA calls are slow and would pollute the first timed requests
    ids = tok("Warm up the kernels. " * 40, add_special_tokens=False).input_ids
    for esc, hand in [(False, "mapped"), (True, "mapped"), (True, "reprefill")]:
        _run(ids, 4, esc, hand)
    yield


app = FastAPI(title="kvx cascade service", lifespan=lifespan)


class Req(BaseModel):
    prompt: str
    max_new_tokens: int = Field(64, ge=1, le=512)
    escalate: bool = False
    handoff: Literal["mapped", "reprefill"] = "mapped"
    chat: bool = False            # wrap the prompt in the Qwen chat template (thinking off)
    return_tokens: bool = False   # include token ids, for comparing outputs between handoffs


def _now(dev) -> float:
    sync(dev)
    return time.perf_counter()


def _encode(r: Req) -> list[int]:
    tok = S["tok"]
    text = r.prompt
    if r.chat:
        text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False).input_ids


@torch.no_grad()
def _run(ids: list[int], max_new: int, escalate: bool, handoff: str) -> dict:
    """Must be called with LOCK held (or during warm-up)."""
    dev, src, tgt, mapper, eos = S["dev"], S["src"], S["tgt"], S["mapper"], S["eos"]
    t0 = _now(dev)
    ctx = torch.tensor([ids[:-1]], device=dev)
    s_cache, _ = prefill(src, ctx)            # stage 1: the small model reads the prompt
    t1 = _now(dev)
    first = {}

    def on_first():
        first["t"] = _now(dev)

    if not escalate:
        out = ar_generate(src, s_cache, ids, max_new, eos, on_first)
        model_used, handoff_ms = SRC_MODEL, 0.0
    else:
        if handoff == "mapped":
            kv = map_with_exact_prefix(mapper, cache_layers(s_cache), src, tgt, ctx, EXACT_PREFIX)
            t_cache = make_cache(kv)
        else:
            t_cache, _ = prefill(tgt, ctx)
        handoff_ms = (_now(dev) - t1) * 1e3
        out = ar_generate(tgt, t_cache, ids, max_new, eos, on_first)
        model_used = TGT_MODEL
    t_end = _now(dev)
    return {
        "model_used": model_used,
        "tokens": out,
        "small_prefill_ms": (t1 - t0) * 1e3,
        "handoff_ms": handoff_ms,                          # map + exact prefix, or full big-model prefill
        "escalation_ttft_ms": (first["t"] - t1) * 1e3,     # from the escalation decision to the first big-model token
        "ttft_ms": (first["t"] - t0) * 1e3,                # whole request: small prefill + handoff + first token
        "total_ms": (t_end - t0) * 1e3,
    }


@app.get("/health")
def health():
    dev = S["dev"]
    mem = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None
    return {"ok": True, "device": str(dev), "src": SRC_MODEL, "tgt": TGT_MODEL, "mapper": MAPPER_PATH,
            "exact_prefix": EXACT_PREFIX, "peak_gpu_mem_mb": mem}


@app.post("/generate")
def generate(r: Req):
    ids = _encode(r)
    if len(ids) < 2:
        raise HTTPException(400, "prompt is too short")
    if len(ids) > MAX_PROMPT_TOKENS:
        raise HTTPException(400, f"prompt has {len(ids)} tokens; the limit is {MAX_PROMPT_TOKENS}")
    t_arrive = time.perf_counter()
    with LOCK:
        queue_ms = (time.perf_counter() - t_arrive) * 1e3
        res = _run(ids, r.max_new_tokens, r.escalate, r.handoff)
    toks = res.pop("tokens")
    res.update({
        "text": S["tok"].decode(toks),
        "handoff": r.handoff if r.escalate else None,
        "prompt_tokens": len(ids),
        "new_tokens": len(toks),
        "queue_ms": queue_ms,
    })
    if r.return_tokens:
        res["token_ids"] = toks
    return res
