#!/usr/bin/env bash
# Delete the kind cluster and everything in it (checkpoints included).
set -euo pipefail
cd "$(dirname "$0")/../.."
source infra/versions.env
kind delete cluster --name "$CLUSTER_NAME"
