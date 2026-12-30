#!/bin/bash
# Runs on the cloud VM (TPU or GPU). Same benchmark as the Colab driver; only the engine and flags differ.
#   KIND=tpu|gpu  STAGES=install,smoke,full  MODEL=Qwen/Qwen3-8B  HW=v6e-1  ENGINES=vllm-torchtpu,vllm-jax
#   LEVELS=1,2,4,8,16  EXTRA="--tensor-parallel-size 1 ..."  bash driver_gce.sh
set -u
cd "$HOME/bench"
mkdir -p logs
export PATH=$HOME/.local/bin:/usr/local/cuda/bin:$PATH
[ -d /usr/local/cuda ] && export CUDA_HOME=/usr/local/cuda
KIND=${KIND:-tpu}
STAGES=${STAGES:-install,smoke}
MODEL=${MODEL:-Qwen/Qwen3-8B}
HW=${HW:-v6e-1}
CTX=${CTX:-36864}
LEVELS=${LEVELS:-1,2,4,8,16}
REPS=${REPS:-3}
CACHE=${CACHE:-on,off}
RUNID=${RUNID:-}
if [ "$KIND" = tpu ]; then
  ENGINES=${ENGINES:-vllm-torchtpu,vllm-jax}
  EXTRA=${EXTRA:---tensor-parallel-size 1 --kv-cache-dtype fp8 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90 --async-scheduling}
  PRIME=${PRIME:-60}
  EXTRA_JAX=${EXTRA_JAX:---tensor-parallel-size 1}   # the JAX backend is started with the fewest flags possible
else
  ENGINES=${ENGINES:-vllm}
  EXTRA=${EXTRA:-}
  PRIME=${PRIME:-0}
fi
stage() { echo "STAGE $(date +%H:%M:%S) $*"; }
has() { [[ ",$STAGES," == *",$1,"* ]]; }
echo "HARDWARE kind=$KIND hw=$HW model=$MODEL engines=$ENGINES stages=$STAGES"
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; }
# torch.compile builds small C helpers at server start: it needs a compiler, ninja and the Python headers
for i in 1 2 3; do   # a fresh VM's automatic updates hold the apt lock for a few minutes, so wait for it
  [ -f /usr/include/python3.12/Python.h ] && command -v gcc >/dev/null && command -v ninja >/dev/null && break
  sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 update -qq >/dev/null 2>&1
  sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 install -y -qq build-essential ninja-build python3-dev >/dev/null 2>&1
done
if [ "$KIND" = gpu ] && ! command -v gcc >/dev/null; then stage "FAILED no C compiler after apt"; stage "done ($STAGES) $RUNID"; exit 1; fi
echo "TOOLS gcc=$(command -v gcc) ninja=$(command -v ninja)"

venv_for() {   # one virtualenv per engine: the three vLLM builds cannot share one
  local v=$HOME/bench/venv_$1
  if [ ! -x $v/bin/python ]; then
    uv venv -p 3.12 $v -q
    case "$1" in
      vllm-torchtpu) UV_TORCH_BACKEND=cpu uv pip install -q -p $v/bin/python vllm-torchtpu aiohttp tokenizers 2>&1 | tail -3 ;;
      vllm-jax)      uv pip install -q -p $v/bin/python vllm-tpu aiohttp tokenizers 2>&1 | tail -3 ;;
      vllm)          uv pip install -q -p $v/bin/python "vllm==0.33.0" aiohttp tokenizers --torch-backend=auto 2>&1 | tail -3
                     PATH=$v/bin:$PATH $v/bin/vllm download-kernels 2>&1 | tail -1 ;;
    esac
  fi
  echo $v
}

for ENGINE in ${ENGINES//,/ }; do
  V=$(venv_for $ENGINE | tail -1)
  PY=$V/bin/python
  export PATH=$V/bin:$PATH
  E=$EXTRA
  [ "$ENGINE" = vllm-jax ] && E=$EXTRA_JAX
  if has install; then
    stage "install $ENGINE"
    $PY - <<'EOF' || { stage "FAILED install $ENGINE"; continue; }
import importlib.metadata as m
def v(p):
    try: return m.version(p)
    except Exception: return None
print("VERSIONS", {p: v(p) for p in ("vllm", "vllm-torchtpu", "vllm-torchtpu-core", "vllm-tpu", "tpu-inference", "torch-tpu", "torch", "jax", "libtpu")})
from vllm.platforms import current_platform
print("VERSIONS platform", current_platform.device_name)
EOF
  fi
  if has smoke; then
    stage "smoke $ENGINE $MODEL on $HW"
    $PY bench_v2.py run --engine $ENGINE --hw ${HW}smoke --model $MODEL --ctx $CTX --levels 1,4 --reps 1 --warmup 10 --duration 40 --drain 10 --cache on --timeout 5400 --extra="$E"
    grep -q '"errors": 0' results_${HW}smoke_${ENGINE}_*.json 2>/dev/null && echo "SMOKE OK $ENGINE" || { echo "SMOKE BAD $ENGINE"; stage "FAILED smoke $ENGINE"; continue; }
  fi
  if has full; then
    stage "full $ENGINE $MODEL on $HW"
    $PY bench_v2.py run --engine $ENGINE --hw $HW --model $MODEL --ctx $CTX --levels $LEVELS --reps $REPS --warmup 20 --duration 90 --drain 20 --stop-ttft 30 --prime $PRIME --cache $CACHE --timeout 5400 --extra="$E"
  fi
done
stage "done ($STAGES) $RUNID"
