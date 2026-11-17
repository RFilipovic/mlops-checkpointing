#!/usr/bin/env bash
# List what is stored in the checkpoints bucket (runs `weed shell` inside the storage pod).
set -euo pipefail
cd "$(dirname "$0")/.."
source infra/versions.env
export PATH="$PWD/.bin:$PATH"
echo "fs.ls -l /buckets/checkpoints/${1:-}" \
  | kubectl --context "kind-$CLUSTER_NAME" -n storage exec -i deploy/seaweedfs -- /usr/bin/weed shell 2>/dev/null \
  | grep -E "^[-d]" || echo "(storage not reachable)"
