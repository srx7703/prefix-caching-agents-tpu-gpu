#!/usr/bin/env python3
"""Tiny OpenAI-compatible server with a block-level prefix cache.

Only for testing bench_v2.py without an accelerator: it generates no text. It
sleeps in proportion to the prompt tokens it would have to compute, keeps an LRU
cache of prompt blocks with a fixed capacity, and reports cached tokens the way
vLLM does.

  python mock_server.py --port 8011                      # cache on
  python mock_server.py --port 8011 --no-cache           # cache off
  python mock_server.py --port 8011 --capacity 200000    # small cache: watch retention fall
"""
import argparse, asyncio, hashlib, json
from collections import OrderedDict

from aiohttp import web

BLOCK = 64   # tokens per cache block
CHARS = 4    # characters counted as one token


def make_app(a):
    cache, stats, running = OrderedDict(), {"queries": 0, "hits": 0}, {"n": 0}

    async def completions(req):
        body = await req.json()
        prompt, n_out = body["prompt"], int(body.get("max_tokens", 16))
        n_prompt = max(1, len(prompt) // CHARS)
        h, keys = hashlib.blake2b(digest_size=8), []
        for b in range(n_prompt // BLOCK):   # key of block b = hash of everything up to its end
            h.update(prompt[b * BLOCK * CHARS:(b + 1) * BLOCK * CHARS].encode())
            keys.append(h.digest())
        hit = 0
        if a.cache:
            for k in keys:
                if k not in cache:
                    break
                hit += 1
            for k in keys:
                cache[k] = None
                cache.move_to_end(k)
            while len(cache) > a.capacity // BLOCK:
                cache.popitem(last=False)
        cached = hit * BLOCK
        stats["queries"] += n_prompt
        stats["hits"] += cached
        running["n"] += 1
        try:
            slow = max(1.0, running["n"] / a.parallel)   # crude stand-in for a shared accelerator
            await asyncio.sleep((n_prompt - cached) / a.prefill_tps * slow)
            usage = {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out,
                     "prompt_tokens_details": {"cached_tokens": cached}}
            if not body.get("stream"):
                await asyncio.sleep(n_out * slow / a.decode_tps)
                return web.json_response({"choices": [{"index": 0, "text": " x" * n_out}], "usage": usage})
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            for _ in range(n_out):
                await asyncio.sleep(slow / a.decode_tps)
                await resp.write(b'data: {"choices": [{"index": 0, "text": " x"}]}\n\n')
            await resp.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
            await resp.write(b"data: [DONE]\n\n")
            return resp
        finally:
            running["n"] -= 1

    async def health(_):
        return web.Response(text="ok")

    async def metrics(_):
        return web.Response(text=(
            f'vllm:prefix_cache_queries_total{{model_name="mock"}} {stats["queries"]}\n'
            f'vllm:prefix_cache_hits_total{{model_name="mock"}} {stats["hits"]}\n'
            f'vllm:kv_cache_usage_perc{{model_name="mock"}} {len(cache) * BLOCK / a.capacity:.4f}\n'))

    async def reset(_):
        cache.clear()
        return web.Response(text="ok")

    app = web.Application(client_max_size=64 * 2 ** 20)
    app.add_routes([web.post("/v1/completions", completions), web.get("/health", health),
                    web.get("/metrics", metrics), web.post("/reset_prefix_cache", reset)])
    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--no-cache", dest="cache", action="store_false")
    p.add_argument("--capacity", type=int, default=50_000_000, help="cache size in tokens")
    p.add_argument("--prefill-tps", type=float, default=400_000, help="prompt tokens computed per second")
    p.add_argument("--decode-tps", type=float, default=2_000, help="tokens generated per second per request")
    p.add_argument("--parallel", type=int, default=8, help="requests served at full speed")
    a = p.parse_args()
    web.run_app(make_app(a), host="127.0.0.1", port=a.port, print=None)
