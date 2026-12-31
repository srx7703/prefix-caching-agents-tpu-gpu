# Prefix caching for coding agents on a TPU and a GPU

Code, results and server logs for the article
[How Many Agents Fit on One Chip? Prefix Caching for Coding Agents on a TPU and a GPU](https://srx7703.github.io/posts/prefix-caching-coding-agents/).

The benchmark replays 198 recorded SWE-agent sessions against vLLM on one Cloud TPU v6e chip and on one
NVIDIA RTX PRO 6000 (Google Cloud G4), with prefix caching enabled and disabled, and measures throughput,
time to first token, cache retention and cost per call at a latency target.

## Contents

| Folder | Contents |
|---|---|
| `code/` | The benchmark harness (`bench_v2.py`), the session file, a mock server for testing, the Google Cloud scripts that ran the experiments, and the results: one summary row per run (`results_*.json`) and one record per request (`raw_*.jsonl`). See `code/README.md`. |
| `server_logs/` | vLLM server logs of the full runs, including the start-up lines that report KV-cache memory, token capacity and block size, and `versions.txt` with the package versions recorded by each run. The home directory of the VM user is replaced by `/home/user`. |
| `blog/` | The article source (`post.md`), the analysis (`analysis.py`, output in `analysis_output.txt`), the figure script (`make_figures.py`, output in `figures/`) and the page builder (`build.py`). |

## Reproducing the analysis and the figures

The analysis needs Python 3.10 or later and no third-party packages. Building the page also needs `pandoc`.

```bash
cd blog
python analysis.py        # prints the numbers the article adds to the summary tables
python make_figures.py    # writes figures/fig1 ... fig10 as SVG
python build.py           # writes prefix-caching-agents-tpu-gpu.html
```

## Rerunning the benchmark

`code/README.md` describes the harness and the commands for each accelerator. The article lists the exact
flags and package versions under "Reproducing the runs".

## Data

`code/sessions.json.gz` contains 200 trajectories from
[nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories)
(CC-BY-4.0), converted to chat messages; 198 of them are replayed. Prices in the article are Google Cloud
on-demand list prices read on 2026-12-30.

## Citation

Song Ruoxuan. "How Many Agents Fit on One Chip? Prefix Caching for Coding Agents on a TPU and a GPU."
December 2026. https://srx7703.github.io/posts/prefix-caching-coding-agents/
