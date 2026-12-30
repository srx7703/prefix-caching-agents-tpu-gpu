#!/bin/bash
# Local helper for the cloud runs. Every VM is created with a time limit and deletes itself when it runs out.
#   ./gce.sh tpu  NAME ZONE CHIPS [HOURS] [flex]     create a TPU v6e VM (CHIPS = 1, 4 or 8)
#   ./gce.sh g4   NAME ZONE [HOURS] [spot|flex]      create a G4 (RTX PRO 6000 Blackwell) VM
#   "flex" = Flex-start: about half the on-demand price and, unlike spot, not reclaimed while running
#   ./gce.sh push NAME ZONE                    copy the benchmark files to the VM
#   ./gce.sh run  NAME ZONE "KIND=tpu STAGES=install,smoke HW=v6e-1"    start the driver in the background
#   ./gce.sh log  NAME ZONE [LINES]            tail the driver log
#   ./gce.sh get  NAME ZONE DEST               fetch result files
#   ./gce.sh rm   NAME ZONE                    delete the VM
#   ./gce.sh ls                                list VMs still alive
set -eu
G=${GCLOUD:-gcloud}
ACCOUNT=${ACCOUNT:?set ACCOUNT to your Google Cloud login}
PROJECT=${PROJECT:?set PROJECT to your Google Cloud project id}
HERE=$(cd "$(dirname "$0")" && pwd)
gc() { "$G" --account "$ACCOUNT" --project "$PROJECT" "$@"; }
cmd=$1; shift
case "$cmd" in
  tpu)
    name=$1; zone=$2; chips=$3; hours=${4:-6}; mode=${5:-}
    extra=""; [ "$mode" = flex ] && extra="--provisioning-model FLEX_START --request-valid-for-duration 30m --reservation-affinity none"
    gc compute instances create "$name" --zone "$zone" --machine-type "ct6e-standard-${chips}t" \
      --image-project ubuntu-os-accelerator-images --image-family ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
      --maintenance-policy TERMINATE --boot-disk-size 300GB --boot-disk-type hyperdisk-balanced \
      --max-run-duration "${hours}h" --instance-termination-action DELETE $extra ;;
  g4)
    name=$1; zone=$2; hours=${3:-6}; spot=${4:-}
    extra=""; [ "$spot" = spot ] && extra="--provisioning-model SPOT"
    [ "$spot" = flex ] && extra="--provisioning-model FLEX_START --request-valid-for-duration 30m --reservation-affinity none"
    gc compute instances create "$name" --zone "$zone" --machine-type g4-standard-48 \
      --image-project ubuntu-os-accelerator-images --image-family ubuntu-accelerator-2404-amd64-with-nvidia-580 \
      --maintenance-policy TERMINATE --boot-disk-size 300GB --boot-disk-type hyperdisk-balanced \
      --max-run-duration "${hours}h" --instance-termination-action DELETE $extra ;;
  push)
    name=$1; zone=$2
    gc compute ssh "$name" --zone "$zone" --quiet --ssh-flag=-n --ssh-flag=-oConnectTimeout=20 --command "mkdir -p ~/bench"
    gc compute scp "$HERE/../bench_v2.py" "$HERE/../sessions.json.gz" "$HERE/driver_gce.sh" "$name:~/bench/" --zone "$zone" --quiet ;;
  run)
    name=$1; zone=$2; env=$3
    gc compute ssh "$name" --zone "$zone" --quiet --ssh-flag=-n --ssh-flag=-oConnectTimeout=20 --command "cd ~/bench && ($env setsid nohup bash driver_gce.sh >> logs.txt 2>&1 < /dev/null &); sleep 1; echo started" ;;
  log)
    name=$1; zone=$2; n=${3:-25}
    gc compute ssh "$name" --zone "$zone" --quiet --ssh-flag=-n --ssh-flag=-oConnectTimeout=20 --command "cut -c1-1600 ~/bench/logs.txt | tail -n $n" ;;
  get)
    name=$1; zone=$2; dest=$3
    mkdir -p "$dest"
    gc compute scp "$name:~/bench/results_*.json" "$name:~/bench/raw_*.jsonl" "$name:~/bench/logs.txt" "$dest/" --zone "$zone" --quiet ;;
  rm)
    name=$1; zone=$2
    gc compute instances delete "$name" --zone "$zone" --quiet ;;
  ls)
    gc compute instances list --format="table(name,zone.basename(),machineType.basename(),status,creationTimestamp)" ;;
  *) echo "unknown command $cmd"; exit 1 ;;
esac
