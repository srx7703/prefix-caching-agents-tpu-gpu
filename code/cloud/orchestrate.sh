#!/bin/bash
# Unattended scheduler. Runs on a small VM inside the project, so the chain keeps going while the laptop is offline.
#   1. wait for the Blackwell (G4) run of Qwen3-8B that is already under way, copying results to the bucket
#   2. delete the G4, start a TPU v6e-1, run the same benchmark with vLLM TorchTPU and then vLLM JAX
#   3. delete the TPU, start a G4 again: Qwen3-8B with an fp8 KV cache (like the TPU), then Qwen3.8-27B
# The project may hold one accelerator at a time. Every VM has a run-time limit and deletes itself when it is reached.
set -u
cd "$HOME/orch"
BUCKET=${BUCKET:?set BUCKET=gs://your-results-bucket}
IMG_TPU="--image-project ubuntu-os-accelerator-images --image-family ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e"
IMG_GPU="--image-project ubuntu-os-accelerator-images --image-family ubuntu-accelerator-2404-amd64-with-nvidia-580"
COMMON="--maintenance-policy TERMINATE --boot-disk-size 300GB --boot-disk-type hyperdisk-balanced --instance-termination-action DELETE --no-service-account --no-scopes"
FLEX="--provisioning-model FLEX_START --request-valid-for-duration 20m --reservation-affinity none"

log() { echo "$(date -u '+%m-%d %H:%M:%S') $*" >> orch.log; gcloud storage cp orch.log "$BUCKET/orch.log" --quiet >/dev/null 2>&1; }
rsh() { gcloud compute ssh "$1" --zone "$2" --quiet --ssh-flag=-n --ssh-flag=-oConnectTimeout=20 --command "$3" 2>/dev/null; }
exists() { gcloud compute instances describe "$1" --zone "$2" --format="value(status)" 2>/dev/null | grep -q .; }

save() {   # NAME ZONE TAG: copy whatever results exist so far to the bucket
  mkdir -p "out/$3"
  gcloud compute scp "$1:~/bench/results_*.json" "$1:~/bench/logs.txt" "out/$3/" --zone "$2" --quiet >/dev/null 2>&1
  gcloud compute scp "$1:~/bench/raw_*.jsonl" "out/$3/" --zone "$2" --quiet >/dev/null 2>&1
  gcloud compute scp "$1:~/bench/server_*.log" "out/$3/" --zone "$2" --quiet >/dev/null 2>&1
  gcloud storage cp -r "out/$3" "$BUCKET/" --quiet >/dev/null 2>&1
}

wait_done() {   # NAME ZONE TAG MARKER MAXMIN: poll until the driver prints MARKER, the VM disappears, or time runs out
  local t0=$(date +%s)
  while true; do
    if ! exists "$1" "$2"; then log "$1 is gone ($3)"; return 1; fi
    save "$1" "$2" "$3"
    if rsh "$1" "$2" "grep -c '$4' ~/bench/logs.txt" | grep -q '^[1-9]'; then save "$1" "$2" "$3"; log "$1 finished ($3)"; return 0; fi
    if [ $(( ($(date +%s) - t0) / 60 )) -ge "$5" ]; then save "$1" "$2" "$3"; log "$1 timed out after $5 min ($3)"; return 2; fi
    sleep 180
  done
}

push_and_run() {   # NAME ZONE "ENV=..."
  local i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12; do rsh "$1" "$2" "mkdir -p ~/bench && echo ok" | grep -q ok && break; sleep 15; done
  gcloud compute scp bench_v2.py sessions.json.gz driver_gce.sh "$1:~/bench/" --zone "$2" --quiet >/dev/null 2>&1
  rsh "$1" "$2" "cd ~/bench && ($3 setsid nohup bash driver_gce.sh >> logs.txt 2>&1 < /dev/null &); sleep 1; echo started" | grep -q started
}

create_vm() {   # NAME MACHINE "IMAGE FLAGS" HOURS ZONEFILE spec...   where spec = zone or zone:flex
  local name=$1 machine=$2 image=$3 hours=$4 zonefile=$5 try spec zone extra
  shift 5
  for try in 1 2 3 4 5 6 7 8; do
    for spec in "$@"; do
      zone=${spec%%:*}; extra=""; [ "$spec" != "$zone" ] && extra=$FLEX
      if gcloud compute instances create "$name" --zone "$zone" --machine-type "$machine" $image $COMMON --max-run-duration "${hours}h" $extra >> create.log 2>&1; then
        echo "$zone" > "$zonefile"; log "$name created in $zone ($([ -n "$extra" ] && echo flex-start || echo on-demand))"; return 0
      fi
    done
    log "$name: attempt $try failed in every zone: $(grep -v '^$' create.log | tail -2 | tr '\n' ' ' | cut -c1-260)"
    sleep 120
  done
  return 1
}

log "scheduler started"

# ---- 1. the G4 run that is already under way
if exists g4-tiera us-central1-b; then
  wait_done g4-tiera us-central1-b g4_qwen3-8b "done (smoke,full)" 150
  gcloud compute instances delete g4-tiera --zone us-central1-b --quiet >> create.log 2>&1; log "g4-tiera deleted"
  sleep 90   # let the quota counter catch up
fi

# ---- 2. TPU v6e-1: Flex-start in the US first (cheaper), then on-demand where the project has quota
if create_vm tpu-tiera ct6e-standard-1t "$IMG_TPU" 5 tpu.zone us-central1-b:flex us-east1-d:flex europe-west4-a europe-west4-a:flex asia-northeast1-b southamerica-west1-a; then
  Z=$(cat tpu.zone)
  if push_and_run tpu-tiera "$Z" "KIND=tpu STAGES=install,smoke,full MODEL=Qwen/Qwen3-8B HW=v6e-1 ENGINES=vllm-torchtpu,vllm-jax LEVELS=1,2,4,8,16 REPS=3 RUNID=tpu1"; then log "TPU run started"; else log "TPU run could not be started"; fi
  wait_done tpu-tiera "$Z" tpu_qwen3-8b "full) tpu1" 285
  gcloud compute instances delete tpu-tiera --zone "$Z" --quiet >> create.log 2>&1; log "tpu-tiera deleted"
  sleep 90
else
  log "no TPU VM could be created; moving on to the GPU runs"
fi

# ---- 3. G4 again: Qwen3-8B with an fp8 KV cache (what the TPU uses), then Qwen3.8-27B
if create_vm g4-tierb g4-standard-48 "$IMG_GPU" 5 g4.zone us-central1-b:flex us-central1-c:flex us-east1-d:flex us-west1-b:flex us-east4-c:flex us-east5-a:flex; then
  Z=$(cat g4.zone)
  if push_and_run g4-tierb "$Z" "KIND=gpu STAGES=install,smoke,full MODEL=Qwen/Qwen3-8B HW=G4-fp8kv CTX=40960 LEVELS=1,4,8,16,32,64 REPS=2 CACHE=on EXTRA=--kv-cache-dtype=fp8 RUNID=g4fp8"; then log "G4 fp8-KV run started"; fi
  wait_done g4-tierb "$Z" g4_qwen3-8b_fp8kv "full) g4fp8" 90
  if push_and_run g4-tierb "$Z" "KIND=gpu STAGES=smoke,full MODEL=Qwen/Qwen3.8-27B HW=G4 CTX=40960 LEVELS=1,4,8,16,32,64 REPS=2 EXTRA=--language-model-only RUNID=g427b"; then log "G4 Qwen3.8-27B run started"; fi
  wait_done g4-tierb "$Z" g4_qwen3.8-27b "full) g427b" 150
  gcloud compute instances delete g4-tierb --zone "$Z" --quiet >> create.log 2>&1; log "g4-tierb deleted"
else
  log "no G4 VM could be created for the second round"
fi

log "all done"
gcloud storage cp create.log "$BUCKET/create.log" --quiet >/dev/null 2>&1
gcloud compute instances delete orch --zone us-central1-a --quiet >/dev/null 2>&1
