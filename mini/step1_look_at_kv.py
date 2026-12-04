"""STEP 1 — What is a KV cache?

When a transformer reads a prompt, every attention layer computes, for every token:
    K (key)   — "what this token offers to be found by"
    V (value) — "what this token hands over once it is attended to"
These are stored so later tokens don't recompute them. That store is the KV cache.

Our whole project is: take the small model's cache and *turn it into* the big model's cache,
so the big model can skip reading the prompt (prefill). First, let's just look at one.

Run:  .venv/bin/python mini/step1_look_at_kv.py
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).eval()

text = "The capital of France is Paris. The capital of Japan is"
ids = tok(text, return_tensors="pt").input_ids
print("tokens:", ids.shape[1], tok.convert_ids_to_tokens(ids[0]))

# 1) One forward pass over the prompt = "prefill". use_cache=True gives us the cache back.
with torch.no_grad():
    out = model(input_ids=ids, use_cache=True)
cache = out.cache

# 2) The cache is a list of layers; each layer holds K and V.
layers = cache.layers  # (transformers >= 4.56)
k0, v0 = layers[0].keys, layers[0].values
print(f"\nnum layers in cache: {len(layers)}")
print(f"K shape per layer: {tuple(k0.shape)}  = (batch, kv_heads, tokens, head_dim)")
print(f"V shape per layer: {tuple(v0.shape)}")

cfg = model.config
print(f"\nfrom config: layers={cfg.num_hidden_layers}  kv_heads={cfg.num_key_value_heads}  "
      f"head_dim={cfg.head_dim}  (query heads={cfg.num_attention_heads}, shared via GQA)")

# 3) Why we can map 0.6B -> 1.7B at all: same cache *shape* per layer.
from transformers import AutoConfig
big = AutoConfig.from_pretrained("Qwen/Qwen3-1.7B")
print(f"Qwen3-1.7B:  layers={big.num_hidden_layers}  kv_heads={big.num_key_value_heads}  head_dim={big.head_dim}")
print("-> same (kv_heads, head_dim), so a token's K at one layer is 8*128 = 1024 numbers in BOTH models.")

# 4) The cache really is what drives generation: next token from the prefill...
print("\nnext token:", repr(tok.decode(out.logits[0, -1].argmax())))

# 5) ...and continuing from the cache gives the same answer as recomputing everything.
nxt = out.logits[0, -1].argmax().view(1, 1)
with torch.no_grad():
    with_cache = model(input_ids=nxt, past_key_values=cache).logits[0, -1]
    from_scratch = model(input_ids=torch.cat([ids, nxt], 1)).logits[0, -1]
print("max |difference| cached vs. recompute:", (with_cache - from_scratch).abs().max().item())

# 6) Peek at magnitudes — note V has some huge outlier channels (this matters in step 4).
for li in [0, len(layers) // 2, len(layers) - 1]:
    k, v = layers[li].keys[0], layers[li].values[0]
    print(f"layer {li:2d}: |K| mean {k.abs().mean():6.2f} max {k.abs().max():7.1f}   "
          f"|V| mean {v.abs().mean():6.2f} max {v.abs().max():7.1f}")
