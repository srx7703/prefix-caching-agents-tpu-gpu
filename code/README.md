# Prefix caching benchmark for agent workloads

Replays real multi-turn coding-agent sessions against an OpenAI-compatible model server and measures, at each number of concurrent agents, throughput, latency and how much of each prompt the server took from its prefix cache. Used for the results in the article (see the top-level README).

## Files

| File | What it is |
|---|---|
| `bench_v2.py` | The benchmark. `prepare` downloads sessions, `run` starts a server (or uses one you started) and runs the load ladder, `report` prints tables and cost at a latency target. |
| `sessions.json.gz` | The 200 sessions used in the article (from `nebius/SWE-agent-trajectories`), so runs do not depend on the dataset server. |
| `mock_server.py` | A fake server with an LRU prefix cache, for testing the benchmark without an accelerator. |
| `make_report.py` | Builds a static HTML results page with charts from result files. |
| `cloud/` | Scripts that ran the experiments on Google Cloud: `gce.sh` (create, copy, run, fetch, delete VMs), `driver_gce.sh` (runs on the VM: install, smoke test, full run), `orchestrate.sh` (unattended scheduler that runs the queue one accelerator at a time), `poll.sh`, `log2rows.py`. |
| `results/` | Summary rows (`results_*.json`) and every measured request (`raw_*.jsonl`) for G4 (Qwen3-8B with bf16 and fp8 KV cache, Qwen3.8-27B), TPU v6e (vLLM TorchTPU and vLLM JAX, bf16 and fp8 KV cache) and the Colab A100 reference. |

## Quick start

```bash
pip install aiohttp tokenizers

# 1. Test the benchmark logic, no accelerator needed
python mock_server.py --port 8011 &
python bench_v2.py run --engine external --base-url http://127.0.0.1:8011 --hw mock \
    --model mock --tokenizer Qwen/Qwen3-8B --levels 1,4,16 --reps 1 --warmup 3 --duration 10 --cache on

# 2. Real run on a GPU with vLLM 0.33.0 installed (the script starts and stops the server)
python bench_v2.py run --engine vllm --hw G4 --model Qwen/Qwen3-8B --levels 1,4,8,16,32,64 --reps 3

# 3. On a TPU, install vllm-torchtpu or vllm-tpu in a Python 3.12 environment and use
#    --engine vllm-torchtpu or --engine vllm-jax, adding the server flags with --extra=
python bench_v2.py run --engine vllm-torchtpu --hw v6e-1 --model Qwen/Qwen3-8B --ctx 36864 \
    --levels 1,2,4,8,16 --extra="--tensor-parallel-size 1 --kv-cache-dtype fp8 --max-num-batched-tokens 2048"

# 4. Tables and cost per 1,000 calls at P95 TTFT <= 2 s
python bench_v2.py report results/*/results_*.json --price G4=4.50 --price v6e-1=2.70 --slo-ttft 2
```

Pass server flags as `--extra="..."` (with `=`): a value that starts with `--` is otherwise read as an option.

## How a run works

* Each simulated agent replays one session in a closed loop: it sends the prompt for turn *k* (everything before the recorded reply), waits for the answer, then sends turn *k+1*. Output length per turn matches the recorded reply (capped at 512 tokens).
* At the start of a load level, agents begin at random points inside sessions so the mix of short and long contexts is steady; those first calls are excluded. Measurement starts 20 s after the last agent's first reply and lasts 90 s.
* A random tag in each run's system prompt keeps one run from reusing another run's cache.
* The server reports `prompt_tokens_details.cached_tokens` for every request (vLLM: `--enable-prompt-tokens-details`). "Hit rate" is cached tokens over prompt tokens; "retention" is the share of the previous turn's prompt that was still cached.

## Running on Google Cloud

`cloud/gce.sh` needs `ACCOUNT` and `PROJECT` set, and `cloud/orchestrate.sh` needs `BUCKET`. Every VM is created with a maximum run time and deletes itself when it ends. G4 VMs need `gcc`, `ninja` and the Python headers before vLLM can start; `driver_gce.sh` installs them and waits for the package lock on a fresh VM.

Two things that cost time in this project:

* **Hybrid-attention models (Qwen3.5 / Qwen3.8).** vLLM's default `--max-num-seqs 1024` can exceed the number of Mamba cache blocks the model gets, and the server then stops at start-up with `max_num_seqs (1024) exceeds available Mamba cache blocks`. Pass a smaller value, e.g. `--extra="--language-model-only --max-num-seqs=128"` for Qwen3.8-27B on one G4 (`--language-model-only` skips the vision tower).
* **Getting a G4.** On a new project the on-demand G4 quota (`GPUS_PER_GPU_FAMILY`) was 0 in every region except us-central1, which was out of stock. Flex-start (`--provisioning-model FLEX_START`) has its own quota and is how every G4 in this project was obtained; a request waits up to `--request-valid-for-duration` and fails if no capacity appears, so try zones one after another.
