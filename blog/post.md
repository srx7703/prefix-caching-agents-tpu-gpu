# How Many Agents Fit on One Chip? Prefix Caching for Coding Agents on a TPU and a GPU

*A replay of 198 recorded coding-agent sessions on one Cloud TPU v6e chip and one NVIDIA RTX PRO 6000, measuring cache memory, latency and cost per call.*

Song Ruoxuan, University of Southern California · December 30, 2026 · about 20 min read

Code, raw results and server logs: <https://github.com/srx7703/prefix-caching-agents-tpu-gpu>

**Summary.**

- With Qwen3-8B and a latency target of 2 s for the 95th-percentile time to first token (TTFT), an NVIDIA RTX PRO 6000 (a Google Cloud G4 instance) served 32 concurrent coding agents with prefix caching enabled and 1 with it disabled. One Cloud TPU v6e chip served 8 agents comfortably (16 at the limit) with caching and 2 without.
- TTFT scaled linearly with the number of uncached prompt tokens, at about 64 ms per 1,000 tokens on the G4 and 54 ms on the v6e, whether or not caching was enabled. Caching reduced the uncached part of a typical call from about 12,000 tokens to a few hundred.
- Capacity was limited by KV-cache memory and could be estimated in advance. Qwen3-8B needs 147 KB of cache per token in bf16, which gives the G4 room for 501,120 tokens, or about 41 agents at the average context length. At 32 agents, no call lost its prefix. At 64 agents, only 18% of each previous turn was still cached and throughput dropped to the level measured with caching disabled.
- Tail latency followed the share of calls whose prefix had been evicted. On the v6e at 16 agents, that share was 12% in one configuration and 4% in another, and the P95 TTFT was 1.9 s and 0.75 s respectively.
- The KV-cache data type changed the cost ranking of the two chips. An initial comparison showed the TPU as cheaper per call, but the TPU server used an fp8 cache and the GPU server a bf16 cache. With fp8 on both, the cost was $0.15 per 1,000 calls on the G4 and $0.17–0.23 on the v6e. The effect of fp8 on answer quality was not measured.
- The agentic benchmark script in the TPU serving repository derives its cache-hit count from latency ranks, so it reports 15 hits out of 16 at any load, with or without caching. The per-request `cached_tokens` value reported by the server is the reliable source.

## Background

Coding agents work in a loop. Each step sends the model the task description together with the full history of the session, the model replies with a single command, a tool executes it, and the output is appended to the history before the next step. The prompt therefore grows with every step while the reply remains short. In the sessions used here, an average call has 12,100 prompt tokens and about 100 output tokens, a ratio of roughly 120 to 1, and almost all of each prompt was already part of the previous one.

<figure>
<img src="figures/fig1-session.svg" alt="Stacked columns for the first 29 model calls of one session. The prompt grows from 2,214 to 22,807 tokens. In every call after the first, almost all of the prompt was already sent in the previous call.">
<figcaption><strong>Figure 1.</strong> The first 29 model calls of one recorded session, in which an agent works on a pyflakes issue (the full session has 40 calls). Each column represents one prompt. Blue shows the tokens already contained in the previous call and orange the tokens added since. Each turn adds between 75 and 1,400 tokens (735 on average) and resends the rest.</figcaption>
</figure>

Prefix caching takes advantage of this repetition. A model server keeps the attention keys and values (the KV cache) computed for earlier prompts. When a new prompt starts with the same tokens, the server reuses the stored values and computes only the remainder. vLLM calls this feature automatic prefix caching [[3]](#ref-3), SGLang implements it with a radix tree over prompts [[6]](#ref-6), and both build on the paged KV-cache layout introduced with vLLM [[5]](#ref-5). Hosted APIs reflect the saving in their prices: Anthropic's standard rate for cache reads is 0.1 times the base input price [[7]](#ref-7), and Groq discounts cached input tokens by 50% [[8]](#ref-8).

Recent publications show how strongly agent workloads depend on caching. In GitHub Copilot's production traces, KV-cache hit rates average 90% within a turn and fall to 52% across turn boundaries [[9]](#ref-9). Hardware benchmarks also moved towards agent workloads in 2026: SemiAnalysis's AgentX replays 393 recorded Claude Code sessions [[10]](#ref-10), Artificial Analysis's AA-AgentPerf reports the number of concurrent agents that a system sustains within latency targets [[11]](#ref-11), and AgentPerfBench describes how chat-style benchmarks miss context growth and saturation [[12]](#ref-12). These efforts mostly cover large models on rack-scale systems.

This post looks at a smaller setting: a single rented accelerator that serves an open-weights model to coding agents. I wanted to know how many agents one chip can serve within a latency target, what determines that number, and what a model call costs. I ran the same workload on two Google Cloud accelerators, one TPU v6e chip with 32 GB of memory and one NVIDIA RTX PRO 6000 Blackwell with 96 GB. The TPU is of particular interest because Google and the vLLM project released vLLM TorchTPU in October 2026. It is a PyTorch-native serving engine for TPUs that complements the existing JAX-based engine, and its feature list includes automatic prefix caching for agentic workloads [[13]](#ref-13) [[14]](#ref-14).

The setup in brief:

- **Sessions:** 198 SWE-agent runs from the public trajectory data set published by Nebius [[1]](#ref-1) [[2]](#ref-2), with 5,457 model calls in total. The average call has 12.1K prompt tokens and the longest 32.5K. All sessions share a system prompt of 1.1K tokens.
- **Models:** Qwen3-8B [[19]](#ref-19) on both chips, and Qwen3.8-27B [[20]](#ref-20) on the GPU only.
- **GPU:** one NVIDIA RTX PRO 6000 Blackwell Server Edition with 96 GB, on a Google Cloud `g4-standard-48` instance [[17]](#ref-17), referred to below as the G4. The server is vLLM 0.33.0.
- **TPU:** one Cloud TPU v6e chip with 32 GB, on a `ct6e-standard-1t` instance [[16]](#ref-16), referred to below as the v6e. Two engines were tested, vLLM TorchTPU 0.33.0 and vLLM JAX 0.33.0.
- **Load:** between 1 and 64 concurrent agents. Each agent waits for an answer before it sends its next turn.
- **Latency target:** a P95 time to first token (TTFT) of at most 2 s.
- **Prices:** on-demand list prices in US regions, $4.50 per hour for the G4 and $2.70 per hour for the v6e chip [[18]](#ref-18).

## 1. Benchmark design

Cache hit rates and speed-ups depend heavily on how a workload is constructed, so this section describes the design choices in some detail.

**Full-session replay.** Each simulated agent replays one recorded session turn by turn. The prompt for turn *k* consists of everything recorded before the model's *k*-th answer, and a session ends when the next prompt would exceed the context window. An earlier version of this benchmark replayed only the first 12 turns of each session. That covered about 15% of the prompt tokens and left out the long contexts where caching has the largest effect.

**Closed-loop load.** An agent sends its next turn only after it has received the previous answer. At the start of a load level, agents begin at random positions within sessions, so short and long contexts are mixed from the beginning. These initial calls are full uncached prompts and are excluded from the results. The measurement window opens 20 s after the last agent has received its first answer and lasts 90 s. Each call generates exactly as many tokens as the recorded answer contained, up to a cap of 512, which keeps the output length identical across configurations.

**Cache isolation.** Each run inserts a random tag into the system prompt, and each replayed session receives its own task number in the first user turn. A run therefore cannot benefit from a cache left behind by an earlier run, and two agents that replay the same session share only the system prompt.

```python
# bench_v2.py: each replay gets a private copy of the session
parts[0] = parts[0].replace("\n", f"\n[run {nonce}]\n", 1)            # system prompt
parts[j] = parts[j].replace("\n", f"\n[task {state['inst']}]\n", 1)   # first user turn
```

**Server-reported cache hits.** When vLLM is started with `--enable-prompt-tokens-details`, it reports for each request how many prompt tokens were served from the cache [[3]](#ref-3). The harness records this value from every streamed response.

```python
# bench_v2.py: one model call (excerpt, reformatted)
payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
           "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}}
...
details = usage.get("prompt_tokens_details") or {}
return {"t0": t0, "t1": t1, "ttft": ttft if ttft is not None else t1 - t0, "e2e": t1 - t0,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": details.get("cached_tokens")}
```

Two metrics are derived from this value. The hit rate is the number of cached tokens divided by the number of prompt tokens. Retention is the share of the previous turn's prompt that was still in the cache when the next turn arrived.

```python
# bench_v2.py: summarize() (excerpt)
keep = [min(1.0, r["cached_tokens"] / r["prev_prompt_tokens"]) for r in later]
row["retention"] = round(statistics.mean(keep), 4)
row["evicted_share"] = round(sum(k < 0.5 for k in keep) / len(keep), 4)
```

Most of the analysis below relies on retention. The hit rate is bounded by the workload (here, 92–97% of each prompt was contained in the previous one), whereas retention measures how much of the reusable prefix the server actually kept. Section 10 describes a benchmark in which hits are inferred from latency instead of being read from the server.

**Capacity and cost.** Capacity is defined as the highest load level at which the P95 TTFT stays at or below 2 s. The cost per 1,000 calls is the hourly price divided by the number of calls served per hour at that level, so throughput beyond the latency target is not counted. Both definitions were fixed before the runs.

Each load level was run three times on the same sessions, except for the fp8 run on the G4 and the 27B model, which were run twice. The data set comprises 147 measurements and 23,816 requests within measurement windows, and no request failed. Between repetitions, calls per second differed by less than 1% at 48 of 55 load levels and by at most 4.0%.

## 2. Single-agent latency

The first measurement uses a single agent, so that requests do not compete for the accelerator. The table shows the median TTFT in milliseconds by prompt length.

| Prompt length | G4, cache on | G4, cache off | v6e, cache on | v6e, cache off | Gain on the G4 |
|---|---|---|---|---|---|
| 0–4K tokens | 25 | 117 | 35 | 112 | 4.6x |
| 4–8K | 35 | 305 | 44 | 262 | 8.8x |
| 8–12K | 91 | 460 | 107 | 380 | 5.1x |
| 12–16K | 142 | 751 | 154 | 646 | 5.3x |
| 16–24K | 104 | 1,266 | 121 | 1,030 | 12.2x |
*v6e: vLLM TorchTPU. All measured single-agent requests from three runs.*

Without caching, TTFT increases with prompt length, from about 0.1 s for prompts below 4K tokens to 1.3 s for prompts of 16–24K tokens on the G4. With caching, it remains close to 0.1 s over the whole range. The improvement lies between 5x and 12x and is largest for the longest prompts.

To see where the improvement comes from, I subtracted the cached tokens from the prompt tokens of each request and plotted TTFT against the remainder.

<figure>
<img src="figures/fig2-ttft-uncached.svg" alt="Two scatter plots, one per chip, of time to first token against uncached prompt tokens for a single agent. Cache-off requests form a straight line up to 1.5 seconds. Cache-on requests sit on the same line near the origin.">
<figcaption><strong>Figure 2.</strong> TTFT against the number of prompt tokens not covered by the cache, for a single agent. Each point is one measured request. The dashed line is a least-squares fit to the requests with caching disabled.</figcaption>
</figure>

With caching disabled, TTFT is linear in prompt length, at 64 ms per 1,000 tokens on the G4 and 54 ms on the v6e (r² = 0.99 in both cases). With caching enabled, the requests follow approximately the same slope (66 and 63 ms per 1,000 uncached tokens) but lie much closer to the origin. On the G4, the median request has 338 uncached tokens instead of 7,589, and its TTFT is 64 ms instead of 374 ms. Caching thus leaves the prefill cost per token unchanged and reduces the number of tokens that have to be processed.

Two practical points follow from this. TTFT can be predicted from the uncached token count, which the server reports for each request. In addition, the two accelerators perform similarly for a single agent: the v6e needs about 17% less time per prompt token, while the G4 generates output tokens faster (12.3 ms per token compared with 14.3 ms).

These slopes apply to one model and to the server settings used here. The TPU server ran with `--max-num-batched-tokens 2048` and the GPU server with the default value, so the figures describe these configurations and should not be read as hardware limits.

*Source: `analysis.py` section B; result folders `g4_qwen3-8b`, `tpu_qwen3-8b`.*

## 3. Capacity under concurrent load

The next measurement increases the number of concurrent agents step by step.

<figure>
<img src="figures/fig3-ladder-g4.svg" alt="Three line charts for the G4 from 1 to 64 agents, cache on and off. Calls per second peak at 4.60 with the cache on at 32 agents and stay near 1 with it off. P95 TTFT stays under half a second with the cache on up to 32 agents and is above 2 seconds from 4 agents with it off. Time per output token is lower with the cache on at every load except 64.">
<figcaption><strong>Figure 3.</strong> Qwen3-8B on the G4 with the default bf16 cache. Each point is the mean of three runs.</figcaption>
</figure>

| Agents | Calls/s on / off | P95 TTFT on / off (ms) | Time per output token on / off (ms) | Prompt tokens from cache | Previous turn still cached | KV cache in use, peak |
|---|---|---|---|---|---|---|
| 1 | 0.81 / 0.57 | 227 / 1,301 | 12.3 / 12.3 | 93% | 99.9% | 6% |
| 4 | 2.63 / 0.83 | 209 / 2,353 | 17.8 / 59.1 | 97% | 99.9% | 19% |
| 8 | 3.20 / 1.00 | 219 / 2,191 | 21.8 / 68.5 | 93% | 99.8% | 20% |
| 16 | 4.33 / 1.17 | 272 / 2,698 | 35.5 / 123.6 | 96% | 99.9% | 39% |
| 32 | 4.60 / 1.09 | 428 / 5,257 | 72.8 / 319.7 | 95% | 99.9% | 83% |
| 64 | 1.11 / 1.10 | 20,684 / 24,102 | 428.5 / 419.7 | 9% | 17.8% | 99% |

With caching disabled, the G4 meets the latency target only for a single agent. At 4 agents, the P95 TTFT already reaches 2.4 s, because each call has to process about 12,000 prompt tokens while other requests wait. With caching enabled, the P95 TTFT stays below 0.5 s up to 32 agents. Throughput at the latency target increases from 0.57 to 4.60 calls per second, a factor of 8. On the v6e, the corresponding figures are 2 agents and 0.90 calls per second without caching, and 8 agents and 3.30 calls per second with caching (16 agents and 3.74 calls per second at the limit), a factor of about 4.

The third panel shows that caching also affects generation speed under load. The vLLM documentation notes that prefix caching reduces prefill time and does not reduce the time spent generating new tokens [[3]](#ref-3). The single-agent measurements agree with this: the time per output token is 12.3 ms with and without caching. Under concurrent load, however, the time per output token is considerably lower with caching, at 17.8 ms compared with 59.1 ms for 4 agents and 72.8 ms compared with 319.7 ms for 32 agents. Prefill and decoding share the same accelerator, so the prefill work that caching avoids leaves more time for decoding in other requests.

*Source: summary rows in `g4_qwen3-8b` and `tpu_qwen3-8b`.*

## 4. Cache eviction and tail latency

At 64 agents, the G4 serves 1.11 calls per second with caching enabled and 1.10 with it disabled. Caching is still active at this load level, but the cache no longer holds the prefixes that the agents need.

<figure>
<img src="figures/fig4-cliff-g4.svg" alt="Two line charts for the G4 with the cache on. Peak KV-cache use rises from 6% at one agent to 83% at 32 and 99% at 64. The share of the previous turn still cached stays at 99.9% up to 32 agents and drops to 17.8% at 64.">
<figcaption><strong>Figure 4.</strong> Qwen3-8B on the G4 with the default bf16 cache and caching enabled. Left: peak usage of the KV-cache memory. Right: share of each previous turn that was still cached when the next turn arrived.</figcaption>
</figure>

Up to 32 agents, 99.9% of each previous turn is still cached when the next turn arrives. At 64 agents, KV-cache usage peaks at 99%, retention falls to 17.8%, and the hit rate drops from 95% to 9%.

The per-request data shows how this happens. At 64 agents, 97% of calls found less than half of their previous prompt in the cache, and the median number of cached tokens for these calls was 1,136, which corresponds to the system prompt shared by all sessions. This is consistent with the way vLLM manages cache blocks [[4]](#ref-4). Blocks that are not referenced by a running request are placed in a free queue and are reused in least-recently-used order when new blocks are needed. Once the prompts of the requests in flight fill the cache, the blocks released at the end of one call are reallocated to other agents before the same agent sends its next call. Only prefixes that are in continuous use, such as the shared system prompt, remain cached. The transition is therefore abrupt, and above the limit the server performs as if caching were disabled.

Close to the limit, the same per-request view explains the tail latency. On the v6e at 16 agents, the cache is 99% full, but most calls still find their prefix.

<figure>
<img src="figures/fig5-per-call.svg" alt="Two horizontal bars for the v6e at 16 agents. With vLLM TorchTPU, 82.9% of calls kept at least 90% of their previous prompt, 5.0% kept between 50 and 90%, and 12.1% lost more than half; the P95 TTFT is 1,930 ms. With vLLM JAX the shares are 93.3%, 2.8% and 4.0%, and the P95 is 746 ms.">
<figcaption><strong>Figure 5.</strong> TPU v6e, Qwen3-8B, fp8 cache, 16 agents. All measured calls from three runs, grouped by the share of the previous prompt that was still cached. The P95 shown here is computed over the pooled calls and therefore differs slightly from the mean of the per-run P95 values in the tables. Section 7 discusses the difference between the two engines.</figcaption>
</figure>

Most calls either keep nearly all of their previous prompt or lose most of it, and few fall in between. Calls that kept their prefix have a median TTFT of about 120 ms. Calls that lost it wait for more than one second, which is similar to calls with caching disabled. When 12% of calls belong to the second group, the P95 TTFT is 1.9 s and reaches the latency target. When 4% do, it is 0.75 s. Once the evicted share exceeds roughly 5%, the P95 is determined by uncached calls. The JAX engine with its default bf16 cache shows the same pattern at 8 agents, where 12% of calls lose their prefix and the P95 TTFT is 2.0 s.

*Source: `analysis.py` section D.*

## 5. Estimating capacity from the model configuration

Because the limit is set by memory, it can be estimated from the model configuration. The KV cache stores one key vector and one value vector per token for each layer and each key/value head. For Qwen3-8B, `config.json` specifies 36 layers, 8 key/value heads and a head dimension of 128 [[19]](#ref-19):

```text
values per token = 2 × 36 layers × 8 KV heads × 128 = 73,728
bytes per token  = 147,456 in bf16 (2 bytes per value)
                 =  73,728 in fp8  (1 byte per value)
```

The server logs agree with this estimate. At start-up, each vLLM server reports the memory that is available for the KV cache after the weights are loaded and the number of tokens that fit into it.

| Setup | Memory for the KV cache | Token capacity (server log) | Bytes per token | Agents at 12.1K tokens each | Observed in the load test |
|---|---|---|---|---|---|
| G4, bf16 cache | 68.82 GiB | 501,120 | 147,460 | 41 | no prefix loss at 32, collapsed at 64 |
| G4, fp8 cache | 68.43 GiB | 996,624 | 73,725 | 82 | no prefix loss at 64, cache 76% full |
| v6e, vLLM TorchTPU, fp8 cache | 12.73 GiB | 185,344 | 73,748 | 15 | no prefix loss at 8; 12% of calls lost the prefix at 16 |
| v6e, vLLM JAX, fp8 cache | 13.49 GiB | 196,352 | 73,769 | 16 | no prefix loss at 8; 4% lost the prefix at 16 |
| v6e, vLLM JAX, bf16 cache (default) | 13.49 GiB | 98,176 | 147,539 | 8 | no prefix loss at 4; 12% lost the prefix at 8; collapsed at 16 |
| G4, Qwen3.8-27B, bf16 cache | 35.17 GiB | 480,412 | 78,606 | 40 | no prefix loss at 16, collapsed at 32 |

The formula agrees with the logged values to within 0.1%. Dividing the token capacity by the average prompt length of 12.1K tokens gives the number of agents whose contexts fit into the cache at the same time. For the 8B model, the measured limits fall where this number predicts. The memory budget on the G4 is as follows. The server sees 94.97 GiB, of which 92% (87.4 GiB) is usable by default. The weights take 15.3 GiB and activations and other overhead about 3 GiB, which leaves 68.8 GiB for the cache.

For this workload, capacity can therefore be approximated as follows:

> agents ≈ (accelerator memory × utilization − weights − overhead) ÷ (bytes per token × average context length)

Three limitations apply to this estimate.

- The average context length varies. Across load levels, the average prompt had between 8K and 18K tokens, depending on which sessions the agents were replaying. The estimate therefore gives a range and not an exact value.
- The 27B model reached its limit earlier than the estimate suggests. At 32 agents, the average prompt had 14.5K tokens, which amounts to about 464K tokens in a cache of 480K. Section 8 describes an additional factor.
- The cache is organized in blocks, and only complete blocks can be reused. The number of cached tokens is always a multiple of 16 on the GPU and of 128 on both TPU engines. Each turn therefore recomputes an average of 8 additional tokens on the G4 and 65 on the v6e, which limits retention to 99.9% and 99.0% respectively.

*Source: `analysis.py` sections A and C; server start-up logs.*

## 6. KV-cache precision: bf16 and fp8

The first complete comparison indicated that the TPU was cheaper per call. One v6e chip at $2.70 per hour served 8 agents at $0.23 per 1,000 calls, while the G4 at $4.50 per hour served 32 agents at $0.27.

The two servers, however, used different data types for the KV cache. The v6e recipe in the vLLM TorchTPU repository sets `--kv-cache-dtype fp8` [[15]](#ref-15), which halves the memory required per token, and I had used the recipe as published. The GPU server used the vLLM default, bf16. I therefore repeated the G4 runs with an fp8 cache.

<figure>
<img src="figures/fig6-fp8-g4.svg" alt="Three line charts for the G4 comparing a bf16 and an fp8 KV cache. With fp8 the cache is about half as full at every load. Calls per second reach 8.31 at 64 agents with fp8 and fall to 1.11 with bf16. P95 TTFT stays under half a second with fp8 at 64 agents and exceeds 20 seconds with bf16.">
<figcaption><strong>Figure 6.</strong> Qwen3-8B on the G4 with caching enabled, comparing the default bf16 KV cache with an fp8 cache. The bf16 values are means of three runs and the fp8 values means of two.</figcaption>
</figure>

| Agents | Calls/s bf16 / fp8 | P95 TTFT bf16 / fp8 (ms) | Time per output token bf16 / fp8 (ms) | Previous turn still cached bf16 / fp8 | KV cache in use, peak bf16 / fp8 |
|---|---|---|---|---|---|
| 1 | 0.81 / 0.82 | 227 / 240 | 12.3 / 11.8 | 99.9% / 99.9% | 6% / 3% |
| 4 | 2.63 / 2.85 | 209 / 195 | 17.8 / 14.9 | 99.9% / 99.9% | 19% / 10% |
| 8 | 3.20 / 3.67 | 219 / 217 | 21.8 / 18.2 | 99.8% / 99.9% | 20% / 10% |
| 16 | 4.33 / 5.45 | 272 / 240 | 35.5 / 27.8 | 99.9% / 99.9% | 39% / 22% |
| 32 | 4.60 / 7.10 | 428 / 312 | 72.8 / 45.1 | 99.9% / 99.9% | 83% / 40% |
| 64 | 1.11 / 8.31 | 20,684 / 445 | 428.5 / 74.0 | 17.8% / 99.9% | 99% / 76% |

With an fp8 cache, the G4 holds twice as many tokens, cache usage is about half as high at every load level, and no call loses its prefix at 64 agents. At that level, the G4 serves 8.31 calls per second with a P95 TTFT of 445 ms, whereas the bf16 configuration had already collapsed. Since 64 agents was the highest level tested, the capacity limit of the G4 with fp8 lies above the measured range. Generation was also faster, by 22% at 16 agents and by 38% at 32 agents. I did not profile the cause. A likely explanation is that less cache data has to be read during decoding.

The cost per 1,000 calls on the G4 decreased from $0.27 to $0.15, which is lower than for any v6e configuration. The earlier ranking was thus a result of the cache data type and not of the hardware.

The fp8 runs measure performance only. The replay fixes the output length and does not evaluate the generated text. At start-up, vLLM logs a warning that an fp8 cache "may cause accuracy drop without a proper scaling factor", and its documentation recommends calibrating the scaling factors on a data set [[21]](#ref-21). These runs used the default scaling factors. Whether an fp8 cache changes the behaviour of a coding agent over a session of 30 turns has not been tested and is the first item listed under future work.

*Source: summary rows in `g4_qwen3-8b` and `g4_qwen3-8b_fp8kv`.*

## 7. Two vLLM engines on the v6e

Two vLLM engines are available for the v6e: TorchTPU, the newer PyTorch-native engine, and the JAX engine, which Google continues to maintain [[13]](#ref-13). I ran both on the same chip with the same model and the same sessions. Each cell of the table below lists the values for TorchTPU with an fp8 cache, JAX with an fp8 cache, and JAX with its default bf16 cache, in this order.

<figure>
<img src="figures/fig7-v6e-backends.svg" alt="Three line charts for the TPU v6e from 1 to 16 agents with three setups. The two fp8 setups overlap up to 8 agents. At 16 agents vLLM JAX with fp8 reaches 4.44 calls per second and vLLM TorchTPU 3.74. vLLM JAX with the default bf16 cache falls to 1.38 calls per second at 16 agents and its P95 wait rises above 9 seconds.">
<figcaption><strong>Figure 7.</strong> Qwen3-8B on one TPU v6e chip with caching enabled. Each point is the mean of three runs.</figcaption>
</figure>

| Agents | Calls/s | P95 TTFT (ms) | Time per output token (ms) | Previous turn still cached | KV cache in use, peak |
|---|---|---|---|---|---|
| 1 | 0.66 / 0.64 / 0.62 | 246 / 266 / 253 | 14.3 / 14.4 / 14.8 | 99.0% / 99.0% / 99.0% | 16% / 15% / 30% |
| 2 | 1.18 / 1.17 / 1.11 | 174 / 180 / 170 | 15.0 / 15.1 / 15.8 | 98.6% / 98.7% / 98.7% | 20% / 18% / 44% |
| 4 | 2.55 / 2.51 / 2.34 | 234 / 248 / 216 | 18.2 / 18.5 / 21.9 | 99.2% / 99.2% / 99.2% | 49% / 50% / 98% |
| 8 | 3.30 / 3.27 / 2.36 | 238 / 242 / 1,969 | 21.0 / 21.1 / 27.3 | 98.7% / 98.7% / 87.3% | 57% / 54% / 98% |
| 16 | 3.74 / 4.44 / 1.38 | 1,986 / 776 / 9,185 | 30.0 / 30.7 / 50.5 | 88.1% / 95.3% / 16.2% | 99% / 99% / 100% |

With the same fp8 cache, the two engines perform almost identically up to 8 agents (3.30 and 3.27 calls per second, 21.0 and 21.1 ms per output token). At 16 agents, the results diverge. JAX serves 4.44 calls per second with a P95 TTFT of 0.78 s. TorchTPU serves 3.74 calls per second with a P95 TTFT of 1.99 s (between 1.81 and 2.23 s in the three runs), which is at the latency target.

I initially attributed this difference to the eviction behaviour of the two engines. The server logs suggest a different explanation. The TorchTPU server had a cache of 185,344 tokens and the JAX server a cache of 196,352 tokens, about 6% more. The TorchTPU server was started with `--gpu-memory-utilization 0.90`, as specified in the recipe, while the JAX server used its default of 0.92. TorchTPU also used slightly more memory before the cache was allocated (15.39 GiB compared with 15.26 GiB). At 16 agents, the prompts of the requests in flight amounted to roughly 180,000 tokens (16 times an average of 11.2K to 11.5K), which is close to both cache sizes. In this range, a difference of 6% in cache size is enough to change the share of calls that lose their prefix from 4% to 12% (Figure 5). The available runs do not allow the effect of the engine to be separated from the effect of the memory setting. They support two narrower statements. The engines perform equally as long as the cache has spare capacity, and close to the limit a difference of a few percent in cache memory can change the P95 TTFT by more than a factor of two.

Default settings have a larger effect than the choice of engine. Started without additional flags, the JAX engine uses a bf16 cache with a capacity of 98,176 tokens. This cache is full at 4 agents, 12% of calls lose their prefix at 8 agents, and performance collapses at 16 agents. When engines are compared, or when a GPU configuration is carried over to a TPU, the cache data type and the memory limit should be checked first.

Start-up time differs as well. The v6e servers needed 2 to 5 minutes to become ready when compiled programs were already cached and 4 to 6 minutes on a first start, compared with about 30 seconds for the G4 server. For a long-running server this is a one-time cost. For autoscaling it determines how quickly additional capacity becomes available.

*Source: summary rows in `tpu_qwen3-8b` and `tpu_qwen3-8b_jaxfp8`; server start-up logs.*

## 8. A larger hybrid model: Qwen3.8-27B

Qwen3.8-27B is a larger and more recent model with a hybrid architecture. Three out of every four of its 64 layers use linear attention, which maintains a state of fixed size instead of keys and values for every token, and every fourth layer uses full attention [[20]](#ref-20). I ran this model on the G4 only. Its bf16 weights require 50 GiB and do not fit on a single v6e chip. In addition, two open bug reports describe corrupted output for hybrid Qwen models on 8-chip v6e configurations, one of them only when prefix caching is enabled [[22]](#ref-22). I did not test those configurations.

<figure>
<img src="figures/fig8-27b.svg" alt="Two line charts for Qwen3.8-27B on the G4, cache on and off. Calls per second peak at 2.13 with the cache on at 16 agents and fall to 0.46 at 32. P95 TTFT stays under one second with the cache on up to 16 agents and is above the 2 second target at every load above one agent with it off.">
<figcaption><strong>Figure 8.</strong> Qwen3.8-27B on the G4 with a bf16 cache. Each point is the mean of two runs.</figcaption>
</figure>

| Agents | Calls/s on / off | P95 TTFT on / off (ms) | Time per output token on / off (ms) | Prompt tokens from cache | Previous turn still cached | KV cache in use, peak |
|---|---|---|---|---|---|---|
| 1 | 0.26 / 0.21 | 284 / 1,707 | 36.8 / 36.7 | 83% | 90.2% | 3% |
| 4 | 1.26 / 0.32 | 358 / 4,011 | 45.8 / 180.6 | 96% | 95.1% | 15% |
| 8 | 1.33 / 0.39 | 535 / 4,112 | 52.8 / 154.1 | 91% | 92.6% | 25% |
| 16 | 2.13 / 0.53 | 620 / 6,069 | 69.3 / 274.6 | 92% | 93.5% | 43% |
| 32 | 0.46 / 0.44 | 9,640 / 13,873 | 696.3 / 710.8 | 6% | 11.8% | 96% |
| 64 | 0.54 / 0.47 | 57,353 / 60,775 | 793.2 / 710.2 | 7% | 13.2% | 98% |

The benefit of caching is similar to that for the 8B model. The G4 serves 16 agents within the latency target with caching enabled (2.13 calls per second, P95 TTFT 0.62 s) and one agent with caching disabled (0.21 calls per second). After the weights are loaded, 35 GiB remain for the cache. Since only 16 layers store keys and values per token, the cache requires 79 KB per token, about half as much as for the 8B model, and holds 480,412 tokens. The limit is nevertheless reached one load level earlier than for the 8B model, and at 32 agents every call loses its prefix.

Below the limit, retention is 90–95%, compared with 99.9% for the 8B model. The block size explains the difference. For hybrid models, vLLM stores the recurrent state only at block boundaries, so a cache hit can resume only at a block boundary [[3]](#ref-3). The server reported a block size of 832 tokens for this model. Accordingly, all cached-token counts are multiples of 832, and each turn recomputes 424 tokens on average in addition to the new ones. For an agent that adds a few hundred tokens per turn, this approximately doubles the prefill work per call. It remains far below the roughly 12,000 tokens that are processed without caching.

*Source: summary rows in `g4_qwen3.8-27b`; `analysis.py` section C.*

## 9. Cost per call

<figure>
<img src="figures/fig9-cost.svg" alt="Horizontal bar chart of cost per 1,000 model calls with the cache on. G4 with fp8 cache: $0.15. v6e with vLLM JAX and fp8: $0.17. v6e with vLLM TorchTPU and fp8: $0.23. G4 with bf16: $0.27. v6e with vLLM JAX and bf16: $0.32. G4 with Qwen3.8-27B: $0.59.">
<figcaption><strong>Figure 9.</strong> Projected cost per 1,000 model calls at the highest load level that keeps the P95 TTFT at or below 2 s, with caching enabled. For the two configurations whose P95 was at the target at their highest level (TorchTPU at 16 agents and JAX with bf16 at 8 agents), the bar uses the level below.</figcaption>
</figure>

| Setup | Cache | Max. agents within the target | Calls/s at that load | $ per hour | $ per 1,000 calls |
|---|---|---|---|---|---|
| G4 · Qwen3-8B · fp8 cache | on | 64 (highest tested) | 8.31 | 4.50 | 0.15 |
| v6e · Qwen3-8B · vLLM JAX · fp8 cache | on | 16 | 4.44 | 2.70 | 0.17 |
| v6e · Qwen3-8B · vLLM TorchTPU · fp8 cache | on | 8 (16 at the limit) | 3.30 (3.74) | 2.70 | 0.23 (0.20) |
| G4 · Qwen3-8B · bf16 cache | on | 32 | 4.60 | 4.50 | 0.27 |
| v6e · Qwen3-8B · vLLM JAX · bf16 cache | on | 4 (8 at the limit) | 2.34 (2.36) | 2.70 | 0.32 (0.32) |
| G4 · Qwen3.8-27B · bf16 cache | on | 16 | 2.13 | 4.50 | 0.59 |
| v6e · Qwen3-8B · vLLM TorchTPU | off | 2 | 0.90 | 2.70 | 0.83 |
| v6e · Qwen3-8B · vLLM JAX | off | 2 | 0.86 | 2.70 | 0.88 |
| G4 · Qwen3-8B | off | 1 | 0.57 | 4.50 | 2.20 |
| G4 · Qwen3.8-27B | off | 1 | 0.21 | 4.50 | 5.92 |
*Cost per 1,000 calls = hourly price ÷ (calls per second × 3.6). The runs with caching disabled used the same flags as the corresponding runs with caching enabled: fp8 for TorchTPU and bf16 for the others.*

One call corresponds to an average agent step with about 12,100 prompt tokens and about 100 output tokens.

At the same latency target and with the same cache data type, caching reduces the cost per call by a factor of 3.6 to 10: from $2.20 to $0.27 on the G4, from $0.83 to $0.23 on the v6e, and from $5.92 to $0.59 for the 27B model. Among the configurations with caching enabled, the cache data type changes the cost by about as much as the choice of accelerator. With matching data types, the G4 has the lower cost per call and supports at least four times as many agents per chip. The v6e is the smaller unit to rent, and at $2.70 per hour it provides capacity for 16 agents at a similar cost per call.

These figures are projections based on measured throughput and list prices. They assume on-demand prices in US regions as of 2026-12-30 [[18]](#ref-18) and not the amounts billed for the runs, full utilization, no start-up time, and a single chip without routing between replicas. At 50% utilization, the cost per call doubles. With several replicas, each request has to be routed to the replica that holds its prefix, which is a separate problem [[25]](#ref-25).

*Source: `analysis.py` section E.*

## 10. Measuring the hit rate

While preparing the TPU runs, I reviewed the agentic benchmark included in the `tpu-inference` repository [[24]](#ref-24) to see how it counts cache hits. Its report contains a line labelled "Turn 1 Prefix Cache Hits".

This value is not based on cache statistics. Within each group of 16 concurrent requests, the script sorts the first-turn requests by TTFT, counts the slowest one as a miss and the remaining 15 as hits. With the default group size, the reported hit rate is therefore always 93.75%, whether or not caching is enabled, and the reported speed-up on hits compares the slowest request of each group with the others. Passing random latencies to the report function reproduces both lines. I reported the problem as issue #4099 [[23]](#ref-23), with a reproduction and a suggested fix, which is to read `cached_tokens` from the usage block that the script already requests. The issue is open at the time of writing.

<figure>
<img src="figures/fig10-hit-rate.svg" alt="Line chart of the share of prompt tokens served from the cache on the G4. It stays between 93% and 97% from 1 to 32 agents and falls to 9.2% at 64. A dashed line marks the constant 93.75% that a rank-based report prints.">
<figcaption><strong>Figure 10.</strong> Hit rate on the G4 according to the per-request <code>cached_tokens</code> value reported by the server, compared with the constant value that a rank-based report prints.</figcaption>
</figure>

On the G4, the measured hit rate lies between 93% and 97% from 1 to 32 agents and is 9% at 64 agents. A constant value of 93.75% is close to the measured rate over most of this range, so the problem is not apparent at low load, and the report does not show the drop that occurs when the cache overflows.

## Recommendations

- Estimate capacity from memory before measuring throughput. The bytes per token follow from the model configuration, the cache size is printed in the server's start-up log, and dividing by the average context length indicated where each limit was reached in these runs.
- Measure cache hits with the per-request `cached_tokens` value reported by the server. A hit rate inferred from latency can be constant by construction.
- Monitor retention and the share of calls that lose their prefix in addition to the hit rate. The hit rate changed little until the cache overflowed, whereas the evicted share accounted for the P95 TTFT at both 4% and 12%.
- Report capacity at a latency target. Above the cache limit, throughput with caching enabled is the same as with caching disabled.
- Keep some cache memory in reserve. In every run with evictions, peak cache usage was 98% or higher, and in that range a few percent of memory determined the P95 TTFT.
- Use the same cache data type and the same memory limit when comparing accelerators or engines. The difference between bf16 and fp8 reversed the cost ranking of the two chips, and a memory limit of 0.90 compared with 0.92 may account for the difference between the two TPU engines.
- Evaluate answer quality before adopting an fp8 cache. It doubled the number of agents per chip in these runs, but its effect on the output was not measured.
- Replay complete sessions in a closed loop. A replay of only the first turns leaves out the long contexts for which caching matters most.
- Check the block size when serving hybrid models, since it limits how much of each turn can be reused.

## Limitations and future work

- The benchmark measures performance only. Model outputs were not evaluated, so the effect of an fp8 KV cache on answer quality is unknown.
- Tool execution time is not modelled. The replay sends the next turn as soon as the previous answer arrives, whereas real agents are idle while tools run. A chip would therefore support more agents than the load levels indicate, and the behaviour of the cache when idle sessions compete with active ones was not measured.
- Each configuration ran on one chip and one server instance, with repetitions executed back to back. The project quota allowed a single accelerator at a time, so multi-chip v6e configurations were not tested.
- Each load level replays a different mix of sessions. The average prompt length ranged from 8K to 18K tokens across levels, which adds variation between levels. The 8-agent level on the G4 is one example.
- The load levels are coarse, since each doubles the previous one, and their range is limited to 64 agents on the G4, which is below the fp8 limit, and 16 agents on the v6e.
- The two TPU engines ran with cache sizes that differed by 6% (Section 7).
- Only two models from one model family were tested, and the 27B model ran only on the G4 with a bf16 cache.
- Costs are projections based on list prices on a given date, full utilization, no start-up time and a single replica.
- SGLang on TPU is not covered. Its TorchTPU build supports only TPU7x, and its JAX build is validated for configurations with four or more chips. The result files also contain a partial reference run on an A100 (Colab) that is not used in the analysis.

The following items are open questions for future work and are not supported by the present data.

- Compare task success with bf16 and fp8 caches on the same sessions.
- Add the recorded tool execution time between turns and determine at which load idle sessions start to be evicted.
- Run both TPU engines with the same memory limit and repeat the 16-agent level, with additional levels at 12 and 20 agents.
- Run a model with 27 to 32 billion parameters on a 4-chip v6e configuration.
- Evaluate KV-cache offloading to host memory, which the TPU engines list as a feature [[13]](#ref-13), as a way to raise the limit without additional accelerator memory.

## About the figures

All figures are generated by `make_figures.py` from the result files, without a plotting library and without manual editing. Figure 1 shows a single session that I selected manually. It contains the first 29 calls of that session, which are the calls replayed in the runs and for which the server reported token counts. Figure 2 contains every measured single-agent request, and no request exceeds the axis limit of 2 s. Figure 5 contains every measured call at that load level. The remaining figures show means over repetitions. Colours are used consistently: blue for caching enabled with the default bf16 cache, orange for caching disabled, aqua for an fp8 cache, and yellow for the second TPU engine with an fp8 cache. Values that do not appear in the summary tables, namely the linear fits, the per-call breakdown and the cache sizes, are printed by `analysis.py`.

## Reproducing the runs

The benchmark consists of a single script. It starts the server, runs the load levels, and writes one summary row per run together with a record for every request.

```bash
# G4 (g4-standard-48), vLLM 0.33.0. For the fp8 run add: --extra="--kv-cache-dtype fp8"
python bench_v2.py run --engine vllm --hw G4 --model Qwen/Qwen3-8B --ctx 40960 \
    --levels 1,4,8,16,32,64 --reps 3 --warmup 20 --duration 90 --drain 20 --stop-ttft 30

# TPU v6e-1 (ct6e-standard-1t), vLLM TorchTPU 0.33.0, flags from the v6e recipe
TT="--tensor-parallel-size 1 --kv-cache-dtype fp8 --max-num-batched-tokens 2048"
TT="$TT --gpu-memory-utilization 0.90 --async-scheduling"
python bench_v2.py run --engine vllm-torchtpu --hw v6e-1 --model Qwen/Qwen3-8B \
    --ctx 36864 --levels 1,2,4,8,16 --reps 3 --warmup 20 --duration 90 --drain 20 \
    --stop-ttft 30 --prime 60 --extra="$TT"

# TPU v6e-1, vLLM JAX 0.33.0. For the fp8 run add --kv-cache-dtype fp8 inside --extra
python bench_v2.py run --engine vllm-jax --hw v6e-1 --model Qwen/Qwen3-8B \
    --ctx 36864 --levels 1,2,4,8,16 --reps 3 --warmup 20 --duration 90 --drain 20 \
    --stop-ttft 30 --prime 60 --extra="--tensor-parallel-size 1"

# Tables and cost at the latency target
python bench_v2.py report results/*/results_*.json \
    --price G4=4.50 --price v6e-1=2.70 --slo-ttft 2
```

The runs recorded the following package versions. On the G4: vllm 0.33.0 with torch 2.14.0 (CUDA 13.2 build). For TorchTPU: vllm-torchtpu 0.33.0, torch-tpu 0.2.0, torch 2.13.0 and libtpu 0.0.50. For JAX: vllm-tpu 0.33.0, jax 0.11.2 and libtpu 0.0.48. All servers used bf16 weights. The 27B run adds `--language-model-only --max-num-seqs=128`. The repository contains the session file, the cloud scripts that created and deleted each VM, the summary rows, the per-request records and the server logs.

## References

1. <a id="ref-1"></a>Nebius, *SWE-agent-trajectories* (80,036 trajectories, CC-BY-4.0). <https://huggingface.co/datasets/nebius/SWE-agent-trajectories>
2. <a id="ref-2"></a>J. Yang, C. E. Jimenez, A. Wettig, K. Lieret et al., *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering*, arXiv:2405.15793, 2024. <https://arxiv.org/abs/2405.15793>
3. <a id="ref-3"></a>vLLM, *Automatic Prefix Caching*, user guide (unversioned "latest" docs, read 2026-12-30). <https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/>
4. <a id="ref-4"></a>vLLM, *Automatic Prefix Caching*, design document: block pool, free queue and LRU eviction (read 2026-12-30). <https://docs.vllm.ai/en/latest/design/prefix_caching/>
5. <a id="ref-5"></a>W. Kwon, Z. Li, S. Zhuang, Y. Sheng et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023, arXiv:2309.06180. <https://arxiv.org/abs/2309.06180>
6. <a id="ref-6"></a>L. Zheng, L. Yin, Z. Xie, C. Sun et al., *SGLang: Efficient Execution of Structured Language Model Programs*, arXiv:2312.07104, 2023. <https://arxiv.org/abs/2312.07104>
7. <a id="ref-7"></a>Anthropic, *Prompt caching*, Claude Platform docs (read 2026-12-30). <https://platform.claude.com/docs/en/build-with-claude/prompt-caching>
8. <a id="ref-8"></a>Groq, *Prompt Caching* (read 2026-12-30). <https://console.groq.com/docs/prompt-caching>
9. <a id="ref-9"></a>B. Liu, H. Qiu, Í. Goiri, R. Fonseca, R. Bianchini, E. Choukse, *Agentic Coding in the Wild: Characterizing GitHub Copilot Traces at Production Scale*, arXiv:2608.00101, 2026. <https://arxiv.org/abs/2608.00101>
10. <a id="ref-10"></a>SemiAnalysis, *AgentX - InferenceXv3: Does CUDA Moat Hold up in Agentic Inferencing?*, 2026-08-24. <https://newsletter.semianalysis.com/p/agentx-inferencexv3-does-cuda-moat>
11. <a id="ref-11"></a>Artificial Analysis, *First results from AA-AgentPerf: the hardware benchmark for the agent era*, 2026-06-12. <https://artificialanalysis.ai/articles/aa-agentperf>
12. <a id="ref-12"></a>C. H. Lau, Z. Cao, K. Wong, Y. Lai et al., *AgentPerfBench: A Benchmarking and Evaluation Suite for Inference Performance of Agentic LLMs*, arXiv:2609.34683, 2026. <https://arxiv.org/abs/2609.34683>
13. <a id="ref-13"></a>Google Developers Blog, *Announcing New vLLM and SGLang Inference Engines on TPU*, 2026-10-20. <https://developers.googleblog.com/announcing-new-vllm-and-sglang-inference-engines-on-tpu/>
14. <a id="ref-14"></a>vLLM Blog, *Introducing vLLM TorchTPU*, 2026-10-20. <https://vllm.ai/blog/2026-10-20-vllm-torchtpu>
15. <a id="ref-15"></a>vllm-torchtpu, *TPU v6e (Trillium) Serving Recipes* (main branch, read 2026-12-30). <https://github.com/vllm-project/vllm-torchtpu/blob/main/docs/deployment/v6e_recipes.md>
16. <a id="ref-16"></a>Google Cloud, *TPU v6e* documentation: 32 GB of HBM per chip. <https://docs.cloud.google.com/tpu/docs/v6e>
17. <a id="ref-17"></a>Google Cloud, *GPU machine types*: G4 with NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB. <https://docs.cloud.google.com/compute/docs/gpus>
18. <a id="ref-18"></a>Google Cloud, *TPU Pricing* and *Accelerator-optimized VM Pricing* (read 2026-12-30: Trillium $2.70 per chip-hour in us-east1 and us-east5; `g4-standard-48` $4.49993 per hour). <https://cloud.google.com/tpu/pricing> · <https://cloud.google.com/products/compute/pricing/accelerator-optimized>
19. <a id="ref-19"></a>Qwen, *Qwen3-8B* model card and `config.json`, Apache-2.0. <https://huggingface.co/Qwen/Qwen3-8B> — A. Yang et al., *Qwen3 Technical Report*, arXiv:2505.09388, 2025. <https://arxiv.org/abs/2505.09388>
20. <a id="ref-20"></a>Qwen, *Qwen3.8-27B* model card and `config.json`, Apache-2.0. <https://huggingface.co/Qwen/Qwen3.8-27B>
21. <a id="ref-21"></a>vLLM, *Quantized KV Cache* (read 2026-12-30). <https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/>
22. <a id="ref-22"></a>vllm-project/tpu-inference issue #3735 and vllm-project/vllm-torchtpu issue #2662, both open on 2026-12-30. <https://github.com/vllm-project/tpu-inference/issues/3735> · <https://github.com/vllm-project/vllm-torchtpu/issues/2662>
23. <a id="ref-23"></a>vllm-project/tpu-inference issue #4099, *Agentic benchmark counts Turn-1 prefix cache hits by TTFT rank, so it always prints (G-1)/G*, reported 2026-12-07, open on 2026-12-30. <https://github.com/vllm-project/tpu-inference/issues/4099>
24. <a id="ref-24"></a>vllm-project/tpu-inference, `scripts/vllm/benchmarking/agentic_benchmark/benchmark_agentic.py` (main branch). <https://github.com/vllm-project/tpu-inference/blob/main/scripts/vllm/benchmarking/agentic_benchmark/benchmark_agentic.py>
25. <a id="ref-25"></a>Google Cloud Blog, *GKE Inference Gateway prefix caching accelerates AI inference*, 2026-06-09. <https://cloud.google.com/blog/products/containers-kubernetes/gke-inference-gateway-prefix-caching-accelerates-ai-inference/>

## Cite this article

This is an independent technical article that has not been peer reviewed. All numbers are derived from the result files and scripts named in each section.

Song Ruoxuan. "How Many Agents Fit on One Chip? Prefix Caching for Coding Agents on a TPU and a GPU." December 2026. <https://srx7703.github.io/posts/prefix-caching-coding-agents/>

```bibtex
@misc{song2026agentsperchip,
  author = {Song, Ruoxuan},
  title  = {{How Many Agents Fit on One Chip? Prefix Caching for Coding Agents
             on a TPU and a GPU}},
  year   = {2026},
  month  = dec,
  note   = {Technical article, not peer reviewed},
  url    = {https://srx7703.github.io/posts/prefix-caching-coding-agents/}
}
```
