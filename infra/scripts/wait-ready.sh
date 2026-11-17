#!/usr/bin/env bash
# Wait until every pod in storage/kubeflow/kubeflow-system is Running+ready (or Completed),
# three checks in a row. After `docker start` the old status still says "Available" for a
# while, so waiting on Deployments alone returns too early.
set -euo pipefail
cd "$(dirname "$0")/../.."
source infra/versions.env
export PATH="$PWD/.bin:$PATH"
K="kubectl --context kind-$CLUSTER_NAME"
start=$(date +%s); ok=0
until (( ok >= 3 )); do
  (( $(date +%s) - start > ${1:-900} )) && { echo "not ready after ${1:-900}s:" >&2; \
    for ns in storage kubeflow kubeflow-system; do $K -n $ns get pods --no-headers; done | awk '$3!="Completed" && $3!="Running"' >&2; exit 1; }
  bad=$(for ns in storage kubeflow kubeflow-system; do $K -n $ns get pods --no-headers 2>/dev/null || echo "x 0/1 ApiDown"; done \
        | awk '{split($2,r,"/"); if (!($3=="Completed" || ($3=="Running" && r[1]==r[2]))) n++} END {print n+0}')
  if (( bad == 0 )); then ok=$((ok + 1)); else ok=0; fi
  sleep 5
done
echo "all pods ready after $(( $(date +%s) - start ))s"
