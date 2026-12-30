"""Loads the committed result files (summary rows and per-request records).

Paths are relative to this folder: ../final_deliverables/code/results holds the
summary rows (results_*.json) and every measured request (raw_*.jsonl).
"""
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "code", "results")
LOGS = os.path.join(HERE, "..", "server_logs")

RAW = {
    "g4_on": "g4_qwen3-8b/raw_G4_vllm_Qwen3-8B_on_20261118-215502.jsonl",
    "g4_off": "g4_qwen3-8b/raw_G4_vllm_Qwen3-8B_off_20261118-215502.jsonl",
    "g4fp8_on": "g4_qwen3-8b_fp8kv/raw_G4-fp8kv_vllm_Qwen3-8B_on_20261207-042140.jsonl",
    "g4_27b_on": "g4_qwen3.8-27b/raw_G4_vllm_Qwen3.8-27B_on_20261207-050123.jsonl",
    "g4_27b_off": "g4_qwen3.8-27b/raw_G4_vllm_Qwen3.8-27B_off_20261207-050123.jsonl",
    "tt_on": "tpu_qwen3-8b/raw_v6e-1_vllm-torchtpu_Qwen3-8B_on_20261119-000103.jsonl",
    "tt_off": "tpu_qwen3-8b/raw_v6e-1_vllm-torchtpu_Qwen3-8B_off_20261119-000103.jsonl",
    "jax_on": "tpu_qwen3-8b/raw_v6e-1_vllm-jax_Qwen3-8B_on_20261119-011945.jsonl",
    "jax_off": "tpu_qwen3-8b/raw_v6e-1_vllm-jax_Qwen3-8B_off_20261119-011945.jsonl",
    "jaxfp8_on": "tpu_qwen3-8b_jaxfp8/raw_v6e-1-jaxfp8_vllm-jax_Qwen3-8B_on_20261119-025540.jsonl",
}
SUMMARY = {
    "g4": "g4_qwen3-8b/results_G4_vllm_Qwen3-8B_20261118-215502.json",
    "g4fp8": "g4_qwen3-8b_fp8kv/results_G4-fp8kv_vllm_Qwen3-8B_20261207-042140.json",
    "g4_27b": "g4_qwen3.8-27b/results_G4_vllm_Qwen3.8-27B_20261207-050123.json",
    "tt": "tpu_qwen3-8b/results_v6e-1_vllm-torchtpu_Qwen3-8B_20261119-000103.json",
    "jax": "tpu_qwen3-8b/results_v6e-1_vllm-jax_Qwen3-8B_20261119-011945.json",
    "jaxfp8": "tpu_qwen3-8b_jaxfp8/results_v6e-1-jaxfp8_vllm-jax_Qwen3-8B_20261119-025540.json",
}
# Server logs that state the KV-cache size each server allocated at start-up.
SERVER_LOGS = {
    "g4": "g4_qwen3-8b/server_G4_vllm_Qwen3-8B_on.log",
    "g4fp8": "g4_qwen3-8b_fp8kv/server_G4-fp8kv_vllm_Qwen3-8B_on.log",
    "g4_27b": "g4_qwen3.8-27b/server_G4_vllm_Qwen3.8-27B_on.log",
    "tt": "tpu_qwen3-8b/server_v6e-1_vllm-torchtpu_Qwen3-8B_on.log",
    "jax": "tpu_qwen3-8b/server_v6e-1_vllm-jax_Qwen3-8B_on.log",
    "jaxfp8": "tpu_qwen3-8b_jaxfp8/server_v6e-1-jaxfp8_vllm-jax_Qwen3-8B_on.log",
}
PRICE = {"g4": 4.50, "g4fp8": 4.50, "g4_27b": 4.50, "tt": 2.70, "jax": 2.70, "jaxfp8": 2.70}
SLO_TTFT_MS = 2000


def raw(key):
    with open(os.path.join(RES, RAW[key])) as f:
        return [json.loads(line) for line in f]


def summary(key):
    with open(os.path.join(RES, SUMMARY[key])) as f:
        return json.load(f)


def mean_rows(key):
    """Mean over repetitions, keyed by (cache, agents)."""
    groups = collections.defaultdict(list)
    for r in summary(key):
        groups[(r["cache"], r["level"])].append(r)
    out = {}
    for k, rows in groups.items():
        o = {"reps": len(rows)}
        for field in rows[0]:
            vals = [r[field] for r in rows
                    if isinstance(r.get(field), (int, float)) and not isinstance(r.get(field), bool)]
            if vals and field not in ("level", "rep"):
                o[field] = sum(vals) / len(vals)
        out[k] = o
    return out


def series(key, cache, field):
    """[(agents, mean value)] sorted by agents."""
    rows = mean_rows(key)
    return sorted((lv, m[field]) for (c, lv), m in rows.items() if c == cache and field in m)


def measured(key, level, warm_only=True):
    """Requests that finished inside the measured window of one load level."""
    return [r for r in raw(key)
            if r["level"] == level and r["in_window"] and r["prompt_tokens"]
            and not (warm_only and r["cold_start"])]


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * p / 100
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def fit(xs, ys):
    """Least-squares line: returns intercept, slope, r squared."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx
    return my - slope * mx, slope, (sxy * sxy / (sxx * syy) if syy else 0.0)
