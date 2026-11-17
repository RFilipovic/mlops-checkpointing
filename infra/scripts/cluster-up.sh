#!/usr/bin/env bash
# Create the kind cluster (1 control-plane + 2 workers) if it does not exist yet.
set -euo pipefail
cd "$(dirname "$0")/../.."
source infra/versions.env
if kind get clusters 2>/dev/null | grep -qx "$CLUSTER_NAME"; then
  echo "cluster $CLUSTER_NAME already exists"
else
  kind create cluster --name "$CLUSTER_NAME" --image "$KIND_NODE_IMAGE" --config infra/kind-config.yaml --wait 120s
fi
kubectl --context "kind-$CLUSTER_NAME" get nodes -o wide
