#!/usr/bin/env bash
# wait_log.sh <trainjob> <regex> [timeout_s]: wait until the newest pod of a TrainJob logs a matching line.
# NEWER_THAN=<RFC3339 UTC time> only accepts a pod created after that moment (e.g. after an interrupt).
set -euo pipefail
cd "$(dirname "$0")/.."
source infra/versions.env
export PATH="$PWD/.bin:$PATH"
K="kubectl --context kind-$CLUSTER_NAME -n ckpt-jobs"
end=$(( $(date +%s) + ${3:-600} ))
while (( $(date +%s) < end )); do
  read -r pod created < <($K get pods -l "jobset.sigs.k8s.io/jobset-name=$1" --sort-by=.metadata.creationTimestamp \
        -o jsonpath='{.items[-1:].metadata.name} {.items[-1:].metadata.creationTimestamp}{"\n"}' 2>/dev/null || true) || true
  # RFC3339 UTC timestamps compare correctly as strings
  if [[ -n "${pod:-}" && ( -z "${NEWER_THAN:-}" || "$created" > "$NEWER_THAN" ) ]] && line=$($K logs "$pod" 2>/dev/null | grep -E "$2" | tail -1) && [[ -n "$line" ]]; then
    echo "[$pod] $line"; exit 0
  fi
  sleep 2
done
echo "timeout waiting for /$2/ in $1" >&2; exit 1
