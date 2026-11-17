#!/usr/bin/env bash
# Interrupt the running training pod to test resume.
#
#   scripts/interrupt.sh graceful   kubectl delete pod      -> SIGTERM, train.py saves + uploads, exits 143
#   scripts/interrupt.sh force      delete --grace-period=0 --force: the API object is gone at once and
#                                   the kubelet kills the container with almost no grace period
#   scripts/interrupt.sh kill       SIGKILL the python process (a hard crash: no save at all)
#   scripts/interrupt.sh node       docker stop the kind worker running the pod (node loss)
#
# Optional: TRAINJOB=<name> to pick a specific TrainJob, otherwise the newest running pod.
set -euo pipefail
cd "$(dirname "$0")/.."
source infra/versions.env
export PATH="$PWD/.bin:$PATH"
MODE="${1:-graceful}"
K="kubectl --context kind-$CLUSTER_NAME -n ckpt-jobs"

sel="jobset.sigs.k8s.io/replicatedjob-name=node"
[[ -n "${TRAINJOB:-}" ]] && sel="jobset.sigs.k8s.io/jobset-name=$TRAINJOB"
pod=$($K get pods -l "$sel" --field-selector=status.phase=Running \
      --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1:].metadata.name}' 2>/dev/null || true)
[[ -z "$pod" ]] && { echo "no running training pod found (selector: $sel)" >&2; exit 1; }
node=$($K get pod "$pod" -o jsonpath='{.spec.nodeName}')
last=$($K logs "$pod" 2>/dev/null | grep -E '^CHECKPOINT_SAVED' | tail -1 || true)
echo "$(date -u +%FT%TZ) interrupting pod=$pod node=$node mode=$MODE"
echo "last checkpoint before interrupt: ${last:-none}"

case "$MODE" in
  graceful) $K delete pod "$pod" --wait=false ;;
  force)    $K delete pod "$pod" --grace-period=0 --force ;;
  kill)     docker exec "$node" pkill -KILL -f '/app/train.py' ;;
  node)
    docker stop "$node"
    echo "worker $node stopped. The pod is evicted after ~30s (runtime toleration) and replaced on the other worker."
    echo "Bring the node back afterwards with:  docker start $node"
    ;;
  *) echo "unknown mode: $MODE (graceful|force|kill|node)" >&2; exit 2 ;;
esac
echo "watch the restart with:  make logs   (look for RESUMED_FROM)"
