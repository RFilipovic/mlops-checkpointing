#!/usr/bin/env bash
# Phase 5 acceptance test: two pipeline runs side by side. The reference run is left alone; the
# other run's training pod is interrupted with each MODE in turn. Afterwards prints both test accuracies.
#   scripts/pipeline_test.sh [modes...]     default: graceful kill force   (needs make port-forward)
set -euo pipefail
cd "$(dirname "$0")/.."
source infra/versions.env
export PATH="$PWD/.bin:$PATH"
K="kubectl --context kind-$CLUSTER_NAME -n ckpt-jobs"
MODES=(${@:-graceful kill force})
EPOCHS=${EPOCHS:-10}; DATASET=${DATASET:-cifar10}
submit() { make -s run-pipeline DATASET=$DATASET EPOCHS=$EPOCHS | awk '/^run id:/ {print $3}'; }
tj_name() { .venv/bin/python -c "import sys; sys.path.insert(0,'training'); import trainjob; print(trainjob.trainjob_name('$1'))"; }

ref=$(submit); int=$(submit)
echo "reference run:   $ref   (TrainJob $(tj_name $ref))"
echo "interrupted run: $int   (TrainJob $(tj_name $int))"
J=$(tj_name "$int")
scripts/wait_log.sh "$J" '^CHECKPOINT_SAVED .*reason=periodic' 1800

for mode in "${MODES[@]}"; do
  sleep $(( 60 + RANDOM % 60 ))
  pod=$($K get pods -l "jobset.sigs.k8s.io/jobset-name=$J" --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1:].metadata.name}')
  echo; echo "=== $mode at $(date -u +%T)  last log: $($K logs "$pod" | grep -E '^(\{"time|CHECKPOINT_SAVED)' | tail -1 | cut -c1-110)"
  t_int=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  TRAINJOB=$J scripts/interrupt.sh "$mode" >/dev/null
  echo "    $(NEWER_THAN="$t_int" scripts/wait_log.sh "$J" '^RESUMED_FROM' 900)"
done

echo; echo "=== waiting for both runs"
.venv/bin/python - "$ref" "$int" <<'PY'
import sys, kfp, boto3, io, torch
client = kfp.Client(host="http://localhost:8080")
s3 = boto3.client("s3", endpoint_url="http://localhost:8333", region_name="us-east-1",
                  **dict(zip(("aws_access_key_id", "aws_secret_access_key"),
                             [l.split("=", 1)[1].strip() for l in open("infra/credentials.env")
                              if l.startswith(("S3_ACCESS_KEY", "S3_SECRET_KEY"))])))
for label, rid in (("reference", sys.argv[1]), ("interrupted", sys.argv[2])):
    run = client.wait_for_run_completion(rid, timeout=3 * 3600)
    acc = None
    if run.state == "SUCCEEDED":
        body = s3.get_object(Bucket="models", Key=f"{rid}/model.pt")["Body"].read()
        acc = torch.load(io.BytesIO(body), weights_only=True)["test_accuracy"]
    print(f"{label:12s} run {rid}: {run.state}  test_accuracy={acc}")
PY
echo; $K get pods -l "jobset.sigs.k8s.io/jobset-name=$J" -o wide
