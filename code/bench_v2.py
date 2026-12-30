#!/usr/bin/env python3
"""Prefix-caching serving benchmark v2: full agent-session replay.

Replays real multi-turn SWE-agent sessions against an OpenAI-compatible server
(vLLM on GPU, vLLM JAX or vLLM TorchTPU on TPU, SGLang, SGLang-JAX) and reports,
for each number of concurrent agents:
  - throughput: model calls/s, prompt tokens/s, output tokens/s
  - latency: time to first token, time per output token, end to end (P50/P95/P99)
  - prefix-cache hits, as reported by the server for every single request
  - retention: how much of a session's previous prompt was still cached

What changed from bench_suite.py (Nov 4):
  - whole sessions up to the context window, not the first 12 turns
  - each turn generates as many tokens as the recorded answer had, not a fixed 32
  - C agents run in a closed loop and start mid-session, so the mix of short and
    long contexts is steady once the first calls are back
  - every setting replays the same sessions; a run nonce in the system prompt
    stops one run from reusing another run's cache
  - cost is taken at the highest load that still meets a latency target

Usage:
  python bench_v2.py prepare --n 200
  python bench_v2.py run --engine vllm --hw G4 --model Qwen/Qwen3-8B
  python bench_v2.py report results_*.json --price G4=4.50 --price v6e-1=2.70

Needs: aiohttp, tokenizers.
"""
import argparse, asyncio, gzip, json, os, random, signal, statistics, subprocess, sys, time
import urllib.request
from collections import defaultdict

import aiohttp

DATASET = ("https://datasets-server.huggingface.co/rows?dataset=nebius/SWE-agent-trajectories"
           "&config=default&split=train")
ASSIST = "<|im_start|>assistant\n"
METRIC_KEYS = ("prefix_cache", "cache_hit", "cache_usage", "token_usage")


# ---------------------------------------------------------------- sessions

def fetch_rows(offset, length, tries=6):
    url = f"{DATASET}&offset={offset}&length={length}"
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as f:
                return json.load(f)["rows"]
        except Exception as ex:   # the dataset server returns HTTP 500 now and then
            wait = 5 * 2 ** i
            print(f"dataset fetch failed ({ex!r}), retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("dataset server kept failing")


def prepare(path, n, rows_file=None):
    """Save n trajectories as plain chat messages. rows_file = a saved API response to convert."""
    if rows_file:
        rows = json.load(open(rows_file))
    else:
        rows = []
        for offset in range(0, n, 50):
            rows += fetch_rows(offset, min(50, n - offset))
    sessions = []
    for k, r in enumerate(rows[:n]):
        row = r.get("row", r)
        traj = row.get("trajectory")
        if not isinstance(traj, list):   # oversized cells come back truncated, as a string
            continue
        msgs = []
        for m in traj:
            role = {"ai": "assistant"}.get(m["role"], m["role"])
            text = m.get("system_prompt") if role == "system" else m.get("text")
            msgs.append({"role": role, "content": text or ""})
        sessions.append({"id": f"{row.get('instance_id', 'row')}#{k}", "messages": msgs})
    json.dump(sessions, open(path, "w"))
    return sessions


def load_raw(path, n):
    """Read sessions.json or sessions.json.gz if either is there; download only as a last resort."""
    for p in (path, path + ".gz"):
        if os.path.exists(p):
            with (gzip.open if p.endswith(".gz") else open)(p, "rt") as f:
                return json.load(f)
    return prepare(path, n)


class Session:
    def __init__(self, sid, parts, calls):
        self.id = sid
        self.parts = parts    # one ChatML string per message
        self.calls = calls    # (index of the assistant message, prompt tokens, answer tokens)


def build_sessions(raw, tokenizer, ctx, max_out, min_calls=4):
    """One model call per recorded assistant message: prompt = everything before it."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer) if os.path.exists(tokenizer) else Tokenizer.from_pretrained(tokenizer)

    def count(texts):
        return [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]

    head = count([ASSIST])[0]
    out = []
    for s in raw:
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in s["messages"]]
        ntok = count(parts)   # ChatML markers are special tokens, so per-message counts add up
        calls, before = [], 0
        for i, m in enumerate(s["messages"]):
            if m["role"] == "assistant" and i > 0:
                answer = min(max_out, max(8, ntok[i] - 5))   # 5 = ChatML wrapper tokens
                if before + head + answer > ctx - 64:        # next turn no longer fits: session ends here
                    break
                calls.append((i, before + head, answer))
            before += ntok[i]
        if len(calls) >= min_calls:
            out.append(Session(s["id"], parts, calls))
    return out


def pool_stats(sessions):
    turns = sorted(len(s.calls) for s in sessions)
    prompt = [c[1] for s in sessions for c in s.calls]
    new = sum(c[1] - (s.calls[k - 1][1] if k else 0) for s in sessions for k, c in enumerate(s.calls))
    return {"sessions": len(sessions), "calls": len(prompt), "turns_median": turns[len(turns) // 2],
            "turns_max": turns[-1], "prompt_tokens_total": sum(prompt), "prompt_tokens_mean": round(statistics.mean(prompt)),
            "prompt_tokens_max": max(prompt), "answer_tokens_mean": round(statistics.mean(c[2] for s in sessions for c in s.calls)),
            "ideal_hit_rate": round(1 - new / sum(prompt), 4)}


# ---------------------------------------------------------------- client

async def call(http, base, model, prompt, max_tokens):
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
               "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    ttft, usage = None, {}
    async with http.post(f"{base}/v1/completions", json=payload) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:200]}")
        async for line in r.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            usage = obj.get("usage") or usage
            choices = obj.get("choices") or []
            if ttft is None and choices and choices[0].get("text"):
                ttft = time.perf_counter() - t0
    t1 = time.perf_counter()
    details = usage.get("prompt_tokens_details") or {}
    return {"t0": t0, "t1": t1, "ttft": ttft if ttft is not None else t1 - t0, "e2e": t1 - t0,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": details.get("cached_tokens")}


def http_session(timeout):
    return aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                 timeout=aiohttp.ClientTimeout(total=timeout), read_bufsize=2 ** 20)


async def run_level(a, sessions, c, warmup, duration, tag):
    """c agents replay sessions back to back. The measured window opens `warmup` seconds
    after every agent has its first call back, and lasts `duration` seconds."""
    rng = random.Random(1000 + c)   # same draw on every engine, chip and repetition
    order = list(range(len(sessions)))
    rng.shuffle(order)
    weights = [len(s.calls) for s in sessions]
    nonce = f"{tag}-{os.urandom(3).hex()}"
    state = {"next": 0, "inst": 0, "stop": False, "cold": c}
    records, errors = [], []
    all_started = asyncio.Event()

    def started():   # an agent's first call is back: one less cold start in flight
        state["cold"] -= 1
        if state["cold"] <= 0:
            all_started.set()

    def instance(sess):
        """A private copy of the session: run nonce in the system prompt, task id in the first user turn.
        Sessions in one run still share the system prompt; nothing else can hit by accident."""
        state["inst"] += 1
        parts = list(sess.parts)
        parts[0] = parts[0].replace("\n", f"\n[run {nonce}]\n", 1)
        j = 1 if len(parts) > 1 else 0
        parts[j] = parts[j].replace("\n", f"\n[task {state['inst']}]\n", 1)
        return parts

    async def agent(http, aid):
        first = True
        while not state["stop"]:
            if first:   # start somewhere inside a session, longer sessions more likely
                sess = rng.choices(sessions, weights)[0]
                start = rng.randrange(len(sess.calls))
            else:
                sess = sessions[order[state["next"] % len(order)]]
                state["next"] += 1
                start = 0
            parts, text, done, prev = instance(sess), "", 0, None
            for k in range(start, len(sess.calls)):
                if state["stop"]:
                    return
                i, est, answer = sess.calls[k]
                text += "".join(parts[done:i])
                done = i
                try:
                    rec = await call(http, a.base_url, a.model, text + ASSIST, answer)
                except Exception as ex:
                    errors.append(repr(ex)[:200])
                    if first and k == start:
                        started()
                    await asyncio.sleep(1)
                    break   # give up on this session, take the next one
                if first and k == start:
                    started()
                rec.update(agent=aid, session=sess.id, turn=k, est_prompt_tokens=est, max_tokens=answer,
                           prev_prompt_tokens=prev, first_call=(k == start),
                           cold_start=(first and start > 0 and k == start))
                records.append(rec)
                prev = rec["prompt_tokens"] or est
                if a.think:   # stand-in for tool execution time between turns
                    await asyncio.sleep(a.think)
            first = False

    kv = []

    async def sample_kv(http):
        """KV-cache occupancy is a live gauge, so it has to be read while the load is on."""
        while not state["stop"]:
            try:
                async with http.get(f"{a.base_url}/metrics") as r:
                    text = await r.text()
                vals = [float(line.rpartition(" ")[2]) for line in text.splitlines()
                        if not line.startswith("#") and ("cache_usage" in line or "token_usage" in line)]
                if vals:
                    kv.append((time.perf_counter(), max(vals)))
            except Exception:
                pass
            await asyncio.sleep(5)

    async with http_session(a.req_timeout) as http:
        t_start = time.perf_counter()
        tasks = [asyncio.create_task(agent(http, i)) for i in range(c)]
        sampler = asyncio.create_task(sample_kv(http))
        try:   # mid-session starts are full, uncached prompts; wait until that burst has drained
            await asyncio.wait_for(all_started.wait(), timeout=a.max_warmup)
        except asyncio.TimeoutError:
            pass
        await asyncio.sleep(warmup)
        lo = time.perf_counter()
        await asyncio.sleep(duration)
        hi = time.perf_counter()
        state["stop"] = True
        _, pending = await asyncio.wait(tasks, timeout=a.drain)   # let in-flight requests finish
        for t in list(pending) + [sampler]:
            t.cancel()
        await asyncio.gather(*tasks, sampler, return_exceptions=True)
    for r in records:
        r["in_window"] = lo <= r["t1"] <= hi
        r["t0"], r["t1"] = round(r["t0"] - t_start, 4), round(r["t1"] - t_start, 4)
    seen = [v for t, v in kv if lo <= t <= hi]
    load = {"warmup_s": round(lo - t_start, 1)}
    if seen:
        load.update(kv_usage_max=round(max(seen), 4), kv_usage_mean=round(statistics.mean(seen), 4))
    return records, errors, load


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summarize(records, duration):
    window = [r for r in records if r["in_window"]]
    warm = [r for r in window if not r["cold_start"]]   # a mid-session start is an artefact of the test

    def ptok(r):
        return r["prompt_tokens"] or r["est_prompt_tokens"]

    def ctok(r):
        return r["completion_tokens"] or r["max_tokens"]

    row = {"calls": len(window), "calls_per_s": round(len(window) / duration, 3),
           "prompt_tok_per_s": round(sum(map(ptok, window)) / duration),
           "output_tok_per_s": round(sum(map(ctok, window)) / duration, 1)}
    series = {"ttft": [r["ttft"] for r in warm], "e2e": [r["e2e"] for r in warm],
              "tpot": [(r["e2e"] - r["ttft"]) / max(1, ctok(r) - 1) for r in warm]}
    for name, vals in series.items():
        for p in (50, 95, 99):
            row[f"{name}_p{p}_ms"] = round(pct(vals, p) * 1e3, 1) if vals else None
    reported = [r for r in warm if r["cached_tokens"] is not None]
    if reported:
        total = sum(map(ptok, reported))
        row["hit_rate"] = round(sum(r["cached_tokens"] for r in reported) / total, 4)
        later = [r for r in reported if r["prev_prompt_tokens"]]
        if later:
            keep = [min(1.0, r["cached_tokens"] / r["prev_prompt_tokens"]) for r in later]
            row["reuse_ceiling"] = round(sum(r["prev_prompt_tokens"] for r in later) / total, 4)
            row["retention"] = round(statistics.mean(keep), 4)
            row["evicted_share"] = round(sum(k < 0.5 for k in keep) / len(keep), 4)
        firsts = [r["cached_tokens"] for r in reported if r["first_call"]]
        if firsts:
            row["first_call_cached_median"] = round(pct(firsts, 50))
    return row


# ---------------------------------------------------------------- server

def server_cmd(a, cache):
    py, ctx, port = sys.executable, str(a.ctx), str(a.port)
    if a.engine in ("vllm", "vllm-jax", "vllm-torchtpu"):   # same command line; the venv decides the backend
        cmd = [py, "-m", "vllm.entrypoints.openai.api_server", "--model", a.model, "--dtype", "bfloat16",
               "--max-model-len", ctx, "--port", port, "--enable-prompt-tokens-details",
               "--enable-prefix-caching" if cache else "--no-enable-prefix-caching"]
    elif a.engine == "sglang":
        cmd = [py, "-m", "sglang.launch_server", "--model-path", a.model, "--dtype", "bfloat16",
               "--context-length", ctx, "--port", port, "--enable-cache-report", "--enable-metrics"]
        cmd += [] if cache else ["--disable-radix-cache"]
    elif a.engine == "sglang-jax":
        cmd = [py, "-u", "-m", "sgl_jax.launch_server", "--model-path", a.model, "--device", "tpu",
               "--dtype", "bfloat16", "--context-length", ctx, "--port", port, "--host", "127.0.0.1",
               "--enable-cache-report"]
        cmd += [] if cache else ["--disable-radix-cache"]
    else:
        raise ValueError(a.engine)
    return cmd + a.extra.split()


def wait_ready(proc, base, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(5)
    return False


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except Exception:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        pass
    time.sleep(15)   # let the chip and the port free up


def scrape(base):
    out = {}
    try:
        with urllib.request.urlopen(f"{base}/metrics", timeout=10) as r:
            for line in r.read().decode().splitlines():
                if line.startswith("#") or not any(k in line for k in METRIC_KEYS):
                    continue
                name, _, val = line.rpartition(" ")
                try:
                    out[name.split("{")[0]] = float(val)
                except ValueError:
                    pass
    except Exception:
        pass
    return out


def server_view(before, after):
    """Cross-check from the server's own counters, covering warm-up and drain as well."""
    def delta(key):
        names = [n for n in after if key in n]
        return sum(after[n] - before.get(n, 0.0) for n in names) if names else None

    hits, queries = delta("prefix_cache_hits"), delta("prefix_cache_queries")
    out = {}
    if hits is not None and queries:
        out["server_hit_rate"] = round(hits / queries, 4)
    return out


def flush(base):
    """Empty the prefix cache between runs where the engine allows it (the nonce is the real guard)."""
    for path in ("/reset_prefix_cache", "/flush_cache"):
        try:
            urllib.request.urlopen(urllib.request.Request(base + path, data=b"", method="POST"), timeout=60).read()
        except Exception:
            pass


# ---------------------------------------------------------------- commands

def cmd_run(a):
    raw = load_raw(a.sessions, a.n)
    sessions = build_sessions(raw, a.tokenizer or a.model, a.ctx, a.max_out)
    print("POOL", json.dumps(pool_stats(sessions)), flush=True)
    levels = [int(x) for x in a.levels.split(",")]
    tag = f"{a.hw}_{a.engine}_{a.model.split('/')[-1]}"
    stamp = time.strftime("%Y%m%d-%H%M%S")   # a second invocation never overwrites an earlier one
    rows = []
    for cache in a.cache.split(","):
        proc, ready = None, None
        if a.engine != "external":
            env = dict(os.environ, VLLM_SERVER_DEV_MODE="1")   # enables /reset_prefix_cache on vLLM
            log = open(f"server_{tag}_{cache}.log", "w")
            t0 = time.time()
            proc = subprocess.Popen(server_cmd(a, cache == "on"), stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, env=env)
            if not wait_ready(proc, a.base_url, a.timeout):
                print("FAILED", tag, cache, "server not ready:", open(log.name, errors="replace").read()[-600:], flush=True)
                stop(proc)
                continue
            ready = round(time.time() - t0)
            print(f"READY {tag}/{cache} in {ready}s", flush=True)
        try:
            async def first_call():
                async with http_session(a.req_timeout) as http:
                    return (await call(http, a.base_url, a.model, "<|im_start|>user\nHello<|im_end|>\n" + ASSIST, 8))["e2e"]
            first = round(asyncio.run(first_call()), 2)   # includes any compile left for the first request
            if a.prime:   # unrecorded load at the top level, so lazy compilation happens before measuring
                asyncio.run(run_level(a, sessions, max(levels), a.prime, 0, "prime"))
            raw_out = open(f"raw_{tag}_{cache}_{stamp}.jsonl", "w")
            for rep in range(a.reps):
                for c in levels:
                    flush(a.base_url)
                    before = scrape(a.base_url)
                    records, errors, load = asyncio.run(run_level(a, sessions, c, a.warmup, a.duration, f"{cache}{rep}c{c}"))
                    row = {"hw": a.hw, "engine": a.engine, "model": a.model, "cache": cache, "level": c, "rep": rep,
                           "think_s": a.think, "ready_s": ready, "first_call_s": first, **load,
                           **summarize(records, a.duration),
                           "errors": len(errors), **server_view(before, scrape(a.base_url))}
                    rows.append(row)
                    print("RESULT", json.dumps(row), flush=True)
                    for e in errors[:3]:
                        print("ERROR", e, flush=True)
                    for r in records:
                        raw_out.write(json.dumps({"cache": cache, "level": c, "rep": rep, **r}) + "\n")
                    raw_out.flush()
                    if (row["ttft_p95_ms"] or 0) > a.stop_ttft * 1e3:   # far past saturation: skip higher levels
                        break
            raw_out.close()
        except Exception as ex:
            print("FAILED", tag, cache, repr(ex)[:400], flush=True)
        finally:
            if proc:
                stop(proc)
    out = f"results_{tag}_{stamp}.json"
    json.dump(rows, open(out, "w"), indent=1)
    print("DONE", out, len(rows), "rows", flush=True)


def cmd_report(a):
    rows = [r for f in a.files for r in json.load(open(f))]
    price = {k: float(v) for k, v in (p.split("=") for p in a.price)}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["hw"], r["engine"], r["model"].split("/")[-1], r["cache"], r["level"])].append(r)

    def mean(rs, key):
        vals = [r[key] for r in rs if r.get(key) is not None]
        return statistics.mean(vals) if vals else None

    def fmt(x, digits=0):
        return "-" if x is None else f"{x:.{digits}f}"

    table = []
    for key, rs in sorted(groups.items()):
        cps = [r["calls_per_s"] for r in rs]
        table.append({"key": key, "reps": len(rs), "cps": statistics.mean(cps),
                      "cps_sd": statistics.stdev(cps) if len(cps) > 1 else 0.0,
                      **{k: mean(rs, k) for k in ("prompt_tok_per_s", "ttft_p50_ms", "ttft_p95_ms", "tpot_p50_ms",
                                                  "tpot_p95_ms", "e2e_p95_ms", "hit_rate", "retention", "errors")}})
    print("| Chip | Engine | Model | Cache | Agents | Calls/s (mean ± sd) | Prompt tok/s | TTFT P50 / P95 ms "
          "| TPOT P50 ms | E2E P95 ms | Hit rate | Retention |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for t in table:
        hw, engine, model, cache, level = t["key"]
        print(f"| {hw} | {engine} | {model} | {cache} | {level} | {t['cps']:.2f} ± {t['cps_sd']:.2f} | "
              f"{fmt(t['prompt_tok_per_s'])} | {fmt(t['ttft_p50_ms'])} / {fmt(t['ttft_p95_ms'])} | "
              f"{fmt(t['tpot_p50_ms'], 1)} | {fmt(t['e2e_p95_ms'])} | {fmt(t['hit_rate'], 3)} | {fmt(t['retention'], 3)} |")

    print(f"\nHighest load that keeps TTFT P95 under {a.slo_ttft:g} s"
          + (f" and TPOT P95 under {a.slo_tpot:g} ms" if a.slo_tpot else "") + ":\n")
    print("| Chip | Engine | Model | Cache | Agents | Calls/s | $/hour | $ per 1K calls | $ per 1M prompt tokens |")
    print("|---|---|---|---|---|---|---|---|---|")
    best = {}
    for t in table:
        ok = (t["ttft_p95_ms"] is not None and t["ttft_p95_ms"] <= a.slo_ttft * 1e3 and not t["errors"]
              and (not a.slo_tpot or (t["tpot_p95_ms"] or 0) <= a.slo_tpot))
        if ok and (t["key"][:4] not in best or t["cps"] > best[t["key"][:4]]["cps"]):
            best[t["key"][:4]] = t
    for key in sorted({t["key"][:4] for t in table}):
        t = best.get(key)
        if not t:
            print(f"| {' | '.join(key)} | none met the target | - | - | - | - |")
            continue
        p = price.get(key[0])
        per_call = f"{p / (t['cps'] * 3600) * 1e3:.3f}" if p else "-"
        per_tok = f"{p / (t['prompt_tok_per_s'] * 3600) * 1e6:.4f}" if p else "-"
        print(f"| {' | '.join(key)} | {t['key'][4]} | {t['cps']:.2f} | {p if p else '-'} | {per_call} | {per_tok} |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="download sessions once")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--out", default="sessions.json")
    s.add_argument("--rows-file", help="convert a saved dataset-server response instead of downloading")

    s = sub.add_parser("run", help="start a server (unless --engine external) and run the load ladder")
    s.add_argument("--engine", required=True, choices=["vllm", "vllm-jax", "vllm-torchtpu", "sglang", "sglang-jax", "external"])
    s.add_argument("--hw", required=True, help="label for the chip, e.g. G4 or v6e-1")
    s.add_argument("--model", default="Qwen/Qwen3-8B")
    s.add_argument("--tokenizer", help="tokenizer.json path or hub id (default: the model)")
    s.add_argument("--ctx", type=int, default=40960, help="context window given to the server")
    s.add_argument("--max-out", type=int, default=512, help="cap on generated tokens per turn")
    s.add_argument("--sessions", default="sessions.json")
    s.add_argument("--n", type=int, default=200, help="sessions to download if the file is missing")
    s.add_argument("--levels", default="1,2,4,8,16,32,64", help="concurrent agents")
    s.add_argument("--cache", default="on,off")
    s.add_argument("--reps", type=int, default=3)
    s.add_argument("--warmup", type=float, default=20, help="seconds between the last cold start and the measured window")
    s.add_argument("--max-warmup", type=float, default=900, help="give up waiting for cold starts after this long")
    s.add_argument("--duration", type=float, default=120)
    s.add_argument("--drain", type=float, default=30, help="seconds to wait for in-flight requests after a level")
    s.add_argument("--prime", type=float, default=0, help="seconds of unrecorded load before the first level")
    s.add_argument("--think", type=float, default=0, help="pause between an agent's turns, seconds")
    s.add_argument("--stop-ttft", type=float, default=60, help="skip higher levels once TTFT P95 passes this, seconds")
    s.add_argument("--req-timeout", type=float, default=900)
    s.add_argument("--timeout", type=int, default=3600, help="server start timeout, seconds")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--base-url", help="server address (default http://127.0.0.1:PORT)")
    s.add_argument("--extra", default="", help="extra server flags")

    s = sub.add_parser("report", help="tables and cost at the latency target")
    s.add_argument("files", nargs="+")
    s.add_argument("--price", action="append", default=[], help="CHIP=dollars per hour, repeatable")
    s.add_argument("--slo-ttft", type=float, default=2.0, help="seconds")
    s.add_argument("--slo-tpot", type=float, default=0, help="milliseconds, 0 = not used")

    a = p.parse_args()
    if a.cmd == "prepare":
        print(f"saved {len(prepare(a.out, a.n, a.rows_file))} sessions to {a.out}")
    elif a.cmd == "run":
        a.base_url = a.base_url or f"http://127.0.0.1:{a.port}"
        cmd_run(a)
    else:
        cmd_report(a)


if __name__ == "__main__":
    main()
