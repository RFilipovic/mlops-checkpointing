#!/usr/bin/env bash
# Phase 4 acceptance test: one TrainJob, interrupted with every mode in turn.
#   scripts/resume_test.sh [modes...]        default: graceful force kill node
# For each interrupt it prints the last checkpoint before it and the RESUMED_FROM line after it.
set -euo pipefail
cd "$(dirname "$0")/.."
source infra/versions.env
export PATH="$PWD/.bin:$PATH"
K="kubectl --context kind-$CLUSTER_NAME -n ckpt-jobs"
MODES=("${@:-graceful force kill node}"); MODES=(${MODES[@]})
JOB="resume-$(date +%m%d-%H%M%S)"; J="train-$JOB"
newest() { $K get pods -l "jobset.sigs.k8s.io/jobset-name=$J" --sort-by=.metadata.creationTimestamp \
             -o jsonpath='{.items[-1:].metadata.name}'; }

make -s train JOB_ID="$JOB" DATASET="${DATASET:-mnist}" EPOCHS="${EPOCHS:-8}" CKPT_EVERY_N_STEPS=100 | tail -1
scripts/wait_log.sh "$J" '"step": 1[5-9]0,' 600 >/dev/null

for mode in "${MODES[@]}"; do
  pod=$(newest); node=$($K get pod "$pod" -o jsonpath='{.spec.nodeName}')
  sleep $(( RANDOM % 8 ))   # land somewhere between two periodic saves
  step=$($K logs "$pod" | grep -oE '"step": [0-9]+' | tail -1 | grep -oE '[0-9]+')
  last=$($K logs "$pod" | grep -E '^CHECKPOINT_SAVED' | tail -1 | grep -oE 'step=[0-9]+' || echo none)
  echo; echo "=== $mode  pod=$pod node=$node  last logged step=$step  last durable checkpoint: $last"
  t0=$(date +%s); t_int=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  scripts/interrupt.sh "$mode" >/dev/null
  res=$(NEWER_THAN="$t_int" scripts/wait_log.sh "$J" '^RESUMED_FROM' 900)
  t1=$(date +%s)
  echo "    old pod said: $($K logs "$pod" 2>/dev/null | grep -E '^(SIGTERM|EXITING|CHECKPOINT_SAVED.*sigterm)' | tr '\n' ' ' || true)"
  echo "    $res"
  echo "    new pod on: $($K get pod "$(newest)" -o jsonpath='{.spec.nodeName}')   seconds from interrupt to resume: $((t1 - t0))"
  if [[ "$mode" == node ]]; then docker start "$node" >/dev/null && echo "    restarted $node"; fi
  NEWER_THAN="$t_int" scripts/wait_log.sh "$J" '^CHECKPOINT_SAVED.*reason=periodic' 900 >/dev/null
done

echo; echo "=== waiting for the TrainJob to finish"
$K wait --for=jsonpath='{.status.conditions[?(@.type=="Complete")].status}'=True trainjob/"$J" --timeout=3600s
$K logs "$(newest)" | grep -E '^TRAINING_COMPLETE'
$K get pods -l "jobset.sigs.k8s.io/jobset-name=$J" -o wide
echo "JOB_ID=$JOB"
