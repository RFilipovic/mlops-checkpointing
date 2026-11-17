# MLOps pipeline on kind + Kubeflow with checkpointing. `make help` lists targets.
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
include infra/versions.env

export PATH := $(CURDIR)/.bin:$(PATH)
CTX     := kind-$(CLUSTER_NAME)
K       := kubectl --context $(CTX)
PY      := .venv/bin/python
NAMESPACES := storage kubeflow ckpt-jobs

# training / pipeline knobs (override on the command line: make train EPOCHS=3 DATASET=mnist)
DATASET ?= cifar10
EPOCHS ?= 10
CKPT_EVERY_N_STEPS ?= 100
MAX_STEPS_PER_EPOCH ?= 0
CKPT_ENABLED ?= true
JOB_ID ?= standalone-$(shell date +%Y%m%d-%H%M%S)
MODE ?= graceful

.PHONY: help tools venv cluster-up cluster-down cluster-stop cluster-start secrets deploy-storage deploy-minio storage-check \
        deploy-kubeflow kfp-hello build-images test lint prepare-data train logs interrupt run-pipeline \
        compile port-forward status all

help: ## list targets
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

# ---------------------------------------------------------------- setup
tools: ## download kind + kubectl into .bin/ (pinned in infra/versions.env)
	@mkdir -p .bin
	@[ -x .bin/kind ] || curl -sSLo .bin/kind https://kind.sigs.k8s.io/dl/$(KIND_VERSION)/kind-linux-amd64
	@[ -x .bin/kubectl ] || curl -sSLo .bin/kubectl https://dl.k8s.io/release/$(KUBECTL_VERSION)/bin/linux/amd64/kubectl
	@chmod +x .bin/kind .bin/kubectl && kind version && kubectl version --client | head -1

venv: ## local Python env for tests and pipeline submission
	@[ -x $(PY) ] || python3 -m venv .venv
	$(PY) -m pip install -q --index-url https://download.pytorch.org/whl/cpu \
	  --extra-index-url https://pypi.org/simple -r training/requirements.txt
	$(PY) -m pip install -q kfp-kubernetes "moto[s3]" pytest ruff

cluster-up: tools ## create the kind cluster (1 control-plane + 2 workers)
	infra/scripts/cluster-up.sh

cluster-down: ## delete the cluster (all data is lost)
	infra/scripts/cluster-down.sh

NODES = $(CLUSTER_NAME)-control-plane $(CLUSTER_NAME)-worker $(CLUSTER_NAME)-worker2

cluster-stop: ## pause the cluster to free RAM (keeps images, datasets, checkpoints)
	docker stop $(NODES)

cluster-start: ## resume a paused cluster and wait until storage + Kubeflow are ready
	docker start $(NODES)
	@echo "waiting for the API server"; for i in $$(seq 1 60); do $K get nodes >/dev/null 2>&1 && break; sleep 5; done
	$K wait --for=condition=Ready nodes --all --timeout=300s
	infra/scripts/wait-ready.sh 900
	@echo "cluster ready - next: make port-forward"

secrets: ## create the s3-credentials Secret (from infra/credentials.env) in every namespace
	@for ns in $(NAMESPACES); do \
	  $K create namespace $$ns --dry-run=client -o yaml | $K apply -f - >/dev/null; \
	  $K -n $$ns create secret generic s3-credentials --from-env-file=infra/credentials.env \
	    --dry-run=client -o yaml | $K apply -f -; \
	done

# ---------------------------------------------------------------- phase 1: storage
deploy-storage: secrets ## S3 storage (SeaweedFS, replaces MinIO) with buckets checkpoints/datasets/models
	$K apply -k infra/storage
	$K -n storage rollout status deploy/seaweedfs --timeout=300s

deploy-minio: deploy-storage ## alias kept from the plan

storage-check: ## phase 1 acceptance: a pod uploads and downloads a file
	$K -n storage run s3-check --rm -i --restart=Never --image=$(APP_IMAGE) --image-pull-policy=IfNotPresent \
	  --overrides='{"spec":{"containers":[{"name":"s3-check","image":"$(APP_IMAGE)","imagePullPolicy":"IfNotPresent","envFrom":[{"secretRef":{"name":"s3-credentials"}}],"command":["python","-c","import checkpoint,io;s=checkpoint.make_s3_client();s.put_object(Bucket=\"checkpoints\",Key=\"_check/hello.txt\",Body=b\"hello\");print(\"buckets:\",[b[\"Name\"] for b in s.list_buckets()[\"Buckets\"]]);print(\"read back:\",s.get_object(Bucket=\"checkpoints\",Key=\"_check/hello.txt\")[\"Body\"].read());s.delete_object(Bucket=\"checkpoints\",Key=\"_check/hello.txt\")"]}]}}'

# ---------------------------------------------------------------- phase 2: kubeflow
deploy-kubeflow: ## KFP standalone + Kubeflow Trainer + our TrainingRuntime/RBAC
	$K apply -k infra/kubeflow/pipelines/cluster-scoped
	$K wait --for condition=established --timeout=120s crd/applications.app.k8s.io
	$K apply -k infra/kubeflow/pipelines
	$K apply --server-side --force-conflicts -k infra/kubeflow/trainer
	$K -n kubeflow-system rollout status deploy/kubeflow-trainer-controller-manager --timeout=600s
	$K -n kubeflow-system rollout status deploy/jobset-controller-manager --timeout=600s
	@echo "applying TrainingRuntime (retrying until the Trainer webhook answers)"
	@for i in $$(seq 1 30); do $K apply -k infra/jobs && break; sleep 10; done
	$(MAKE) secrets
	@echo "waiting for Kubeflow Pipelines (first start pulls many images, can take 10+ min)"
	$K -n kubeflow wait --for=condition=Available deploy --all --timeout=1800s

kfp-hello: ## phase 2 acceptance: hello-world pipeline + trivial TrainJob
	$(PY) scripts/kfp_hello.py
	$(PY) training/trainjob.py submit --job-id hello-$(shell date +%s) --wait \
	  --env DATASET=fake --env EPOCHS=1 --env MAX_STEPS_PER_EPOCH=5 --env CKPT_ENABLED=false

# ---------------------------------------------------------------- build / test
build-images: ## build the app image and load it into all kind nodes
	docker build -t $(APP_IMAGE) training
	kind load docker-image $(APP_IMAGE) --name $(CLUSTER_NAME)

test: ## unit tests + lint
	$(PY) -m pytest -q
	$(PY) -m ruff check training pipelines

# ---------------------------------------------------------------- phase 3/4: training
prepare-data: ## put DATASET into s3://datasets (the pipeline does this itself)
	-$K -n ckpt-jobs delete pod prepare-$(DATASET) --ignore-not-found >/dev/null
	$K -n ckpt-jobs run prepare-$(DATASET) -i --rm --restart=Never --image=$(APP_IMAGE) \
	  --overrides='{"spec":{"containers":[{"name":"prepare","image":"$(APP_IMAGE)","imagePullPolicy":"IfNotPresent","envFrom":[{"secretRef":{"name":"s3-credentials"}}],"command":["python","-c","import logging,checkpoint,data;logging.basicConfig(level=logging.INFO);print(data.prepare_dataset(\"$(DATASET)\",checkpoint.make_s3_client()))"]}]}}'

train:## standalone TrainJob (JOB_ID=..., DATASET, EPOCHS, CKPT_ENABLED=false for the baseline)
	@echo "JOB_ID=$(JOB_ID)  (resubmitting the same JOB_ID resumes it)"
	$(PY) training/trainjob.py submit --job-id $(JOB_ID) \
	  --env DATASET=$(DATASET) --env EPOCHS=$(EPOCHS) --env CKPT_EVERY_N_STEPS=$(CKPT_EVERY_N_STEPS) \
	  --env MAX_STEPS_PER_EPOCH=$(MAX_STEPS_PER_EPOCH) --env CKPT_ENABLED=$(CKPT_ENABLED)

logs: ## follow the newest training pod (shows RESUMED_FROM / CHECKPOINT_SAVED lines)
	@pod=$$($K -n ckpt-jobs get pods -l jobset.sigs.k8s.io/replicatedjob-name=node \
	  --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1:].metadata.name}'); \
	echo "== $$pod"; $K -n ckpt-jobs logs -f $$pod

interrupt: ## kill the training pod: MODE=graceful|force|kill|node
	scripts/interrupt.sh $(MODE)

status: ## TrainJobs, pods and checkpoints at a glance
	@$K -n ckpt-jobs get trainjobs,pods -o wide
	@echo; scripts/list_checkpoints.sh

# ---------------------------------------------------------------- phase 5: pipeline
compile: ## compile pipelines/pipeline.yaml
	$(PY) -m pipelines.run_pipeline --compile-only

run-pipeline: ## submit prepare_data -> train -> evaluate (needs make port-forward)
	$(PY) -m pipelines.run_pipeline --dataset $(DATASET) --epochs $(EPOCHS) \
	  --ckpt-every-n-steps $(CKPT_EVERY_N_STEPS) --max-steps-per-epoch $(MAX_STEPS_PER_EPOCH) \
	  $(if $(filter false,$(CKPT_ENABLED)),--no-ckpt,)

port-forward: ## KFP UI/API :8080, storage browser :8888, S3 API :8333 (Ctrl-C to stop)
	@echo "KFP UI: http://localhost:8080   storage browser: http://localhost:8888   S3: http://localhost:8333"
	@trap 'kill 0' EXIT; \
	$K -n kubeflow port-forward svc/ml-pipeline-ui 8080:80 & \
	$K -n storage port-forward svc/seaweedfs 8888:8888 8333:8333 & \
	wait

all: cluster-up build-images deploy-storage storage-check deploy-kubeflow ## everything up to a ready cluster
