#!/usr/bin/env python3
"""Prints every number the post adds on top of the summary tables.

    python analysis.py > analysis_output.txt

Sections:
  A  KV-cache size per server (read from the server logs) against the formula
  B  first-token wait against the number of tokens the cache did not cover
  C  how much of the previous prompt each call found in the cache
  D  what share of calls lost their prefix at the load where the cache fills
  E  capacity and cost at the latency target
  F  run-to-run spread
"""
import collections
import os
import re
import statistics as st

from results_io import (LOGS, PRICE, RAW, SERVER_LOGS, SLO_TTFT_MS, SUMMARY, fit, mean_rows,
                        measured, pct, raw, summary)

NAMES = {"g4": "G4, bf16 cache", "g4fp8": "G4, fp8 cache", "tt": "v6e, vLLM TorchTPU, fp8 cache",
         "jaxfp8": "v6e, vLLM JAX, fp8 cache", "jax": "v6e, vLLM JAX, bf16 cache",
         "g4_27b": "G4, Qwen3.8-27B, bf16 cache"}
# Qwen3-8B config.json: 36 layers, 8 key/value heads, head dimension 128.
LAYERS, KV_HEADS, HEAD_DIM = 36, 8, 128
MEAN_PROMPT = 12_100   # mean prompt tokens per call over the whole session pool


def section(title):
    print("\n" + title + "\n" + "-" * len(title))


def kv_tokens(key):
    path = os.path.join(LOGS, SERVER_LOGS[key])
    if not os.path.exists(path):
        return None, None
    text = open(path, errors="replace").read()
    tokens = re.search(r"KV cache size: ([\d,]+) tokens", text)
    gib = re.search(r"Available KV cache memory: ([\d.]+) GiB", text) or re.search(r"total_hbm_avail_gb=([\d.]+)GiB", text)
    return (int(tokens.group(1).replace(",", "")) if tokens else None, float(gib.group(1)) if gib else None)


section("A. KV-cache size allocated by each server")
print(f"formula: 2 x {LAYERS} layers x {KV_HEADS} KV heads x {HEAD_DIM} dims = {2 * LAYERS * KV_HEADS * HEAD_DIM:,} values per token "
      f"-> {2 * LAYERS * KV_HEADS * HEAD_DIM * 2:,} bytes (bf16), {2 * LAYERS * KV_HEADS * HEAD_DIM:,} bytes (fp8)")
CAP = {}
for key in ("g4", "g4fp8", "tt", "jaxfp8", "jax", "g4_27b"):
    tokens, gib = kv_tokens(key)
    CAP[key] = tokens
    if tokens:
        print(f"{NAMES[key]:34s} {tokens:>9,} tokens in {gib:5.2f} GiB = {gib * 2**30 / tokens:,.0f} bytes per token; "
              f"agents that fit at {MEAN_PROMPT:,} tokens each: {tokens / MEAN_PROMPT:.0f}")

section("B. First-token wait vs. tokens not covered by the cache (one agent)")
for name, keys in (("G4 cache off", ["g4_off"]), ("G4 cache on", ["g4_on"]), ("G4 both", ["g4_on", "g4_off"]),
                   ("v6e TorchTPU cache off", ["tt_off"]), ("v6e TorchTPU cache on", ["tt_on"]),
                   ("v6e TorchTPU both", ["tt_on", "tt_off"]), ("v6e JAX cache off", ["jax_off"]),
                   ("G4 27B cache off", ["g4_27b_off"]), ("G4 27B cache on", ["g4_27b_on"])):
    rs = [r for k in keys for r in measured(k, 1)]
    unc = [(r["prompt_tokens"] - (r["cached_tokens"] or 0)) / 1000 for r in rs]
    ttft = [r["ttft"] * 1000 for r in rs]
    a, b, r2 = fit(unc, ttft)
    print(f"{name:24s} n={len(rs):4d}  median uncached={st.median(unc) * 1000:6.0f} tokens  median wait={st.median(ttft):5.0f} ms  "
          f"fit: {a:6.1f} ms + {b:5.1f} ms per 1,000 uncached tokens (r2={r2:.3f})")

section("C. Tokens of the previous prompt not found in the cache (calls that kept at least half)")
for key, level in (("g4_on", 16), ("g4fp8_on", 32), ("tt_on", 8), ("jaxfp8_on", 8), ("g4_27b_on", 16)):
    rs = [r for r in measured(key, level) if r["prev_prompt_tokens"] and r["cached_tokens"] is not None
          and r["cached_tokens"] / r["prev_prompt_tokens"] >= 0.5]
    lost = [r["prev_prompt_tokens"] - r["cached_tokens"] for r in rs]
    block = next(b for b in (832, 128, 16) if all(r["cached_tokens"] % b == 0 for r in rs))
    print(f"{key:10s} {level:2d} agents  n={len(rs):4d}  mean {st.mean(lost):6.1f}  max {max(lost):4d}  "
          f"cached counts are all multiples of {block}")

section("D. Share of calls that lost their prefix")
for key, level in (("g4_on", 32), ("g4_on", 64), ("g4fp8_on", 64), ("tt_on", 8), ("tt_on", 16), ("jaxfp8_on", 16),
                   ("jax_on", 4), ("jax_on", 8), ("jax_on", 16), ("g4_27b_on", 16), ("g4_27b_on", 32)):
    rs = [r for r in measured(key, level) if r["prev_prompt_tokens"] and r["cached_tokens"] is not None]
    keep = [min(1.0, r["cached_tokens"] / r["prev_prompt_tokens"]) for r in rs]
    groups = {"kept >=90%": [r for r, k in zip(rs, keep) if k >= 0.9],
              "partly": [r for r, k in zip(rs, keep) if 0.5 <= k < 0.9],
              "lost >half": [r for r, k in zip(rs, keep) if k < 0.5]}
    parts = []
    for name, g in groups.items():
        med = f"{st.median(r['ttft'] * 1000 for r in g):5.0f} ms" if g else "    -   "
        parts.append(f"{name} {len(g) / len(rs) * 100:5.1f}% (median wait {med})")
    lost = groups["lost >half"]
    tail = f"  lost calls still found {st.median(r['cached_tokens'] for r in lost):.0f} tokens (median)" if lost else ""
    print(f"{key:10s} {level:2d} agents n={len(rs):4d}  " + "  ".join(parts)
          + f"  P95 wait {pct([r['ttft'] * 1000 for r in rs], 95):6.0f} ms" + tail)

section("E. Capacity and cost at P95 first-token wait <= 2 s")
for key in ("g4fp8", "jaxfp8", "tt", "g4", "jax", "g4_27b"):
    rows = mean_rows(key)
    for cache in ("on", "off"):
        ok = [(lv, m) for (c, lv), m in sorted(rows.items()) if c == cache and m["ttft_p95_ms"] <= SLO_TTFT_MS]
        if not ok:
            continue
        lv, m = max(ok, key=lambda x: x[1]["calls_per_s"])
        cost = PRICE[key] / (m["calls_per_s"] * 3.6)
        print(f"{NAMES[key]:34s} cache {cache:3s}: {lv:2d} agents, {m['calls_per_s']:.2f} calls/s, "
              f"P95 wait {m['ttft_p95_ms']:5.0f} ms, ${cost:.2f} per 1,000 calls, "
              f"{m['prompt_tok_per_s']:,.0f} prompt tokens/s, {m['output_tok_per_s']:.0f} output tokens/s")

section("F. Run-to-run spread in calls per second")
levels = under = 0
worst = 0.0
for key in SUMMARY:
    groups = collections.defaultdict(list)
    for r in summary(key):
        groups[(r["cache"], r["level"])].append(r["calls_per_s"])
    for vals in groups.values():
        if len(vals) > 1:
            spread = (max(vals) - min(vals)) / (sum(vals) / len(vals))
            levels += 1
            under += spread < 0.01
            worst = max(worst, spread)
rows = [r for key in SUMMARY for r in summary(key)]
in_window = sum(1 for key in RAW for r in raw(key) if r["in_window"])
print(f"{len(rows)} measurements, {sum(r['errors'] for r in rows)} failed requests, {in_window:,} requests inside measured windows")
print(f"{under} of {levels} load levels differ by under 1% between repetitions; largest spread {worst * 100:.1f}%")
