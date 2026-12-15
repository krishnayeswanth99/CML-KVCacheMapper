#!/usr/bin/env bash
# Run the presentation-day checks (G, A, E from TODO.md) for the 0.6B -> 4B pair on one GCP L4.
# Runs from the laptop. Project cml-hw1 (NYU account); about $1/h on-demand, paid from the trial credit.
# The VM itself is made and destroyed with Terraform (infra/gcp/main.tf). Run from the repo root:
#   bash scripts/gcp_l4.sh up       # terraform apply, trying L4 zones in turn until one is not stocked out
#   bash scripts/gcp_l4.sh down     # terraform destroy: VM and disk deleted, billing stops
#   bash scripts/gcp_l4.sh run      # copy the working tree + start scripts/gcp_remote.sh in the background
#   bash scripts/gcp_l4.sh sync     # copy the working tree again (code fixes), without starting anything
#   bash scripts/gcp_l4.sh go       # let the remote script start its evals
#   bash scripts/gcp_l4.sh status   # last lines of the remote log
#   bash scripts/gcp_l4.sh fetch    # copy results (json + log, no calib) from the VM to $RUN_DIR
#   bash scripts/gcp_l4.sh pull     # copy results from the bucket (works after the VM is gone)
set -euo pipefail
PROJECT=cml-hw1
VM=kvx-l4
G="gcloud --project $PROJECT --account kp3487@nyu.edu"
TF_DIR=$(cd "$(dirname "$0")/../infra/gcp" && pwd)
zone() { terraform -chdir="$TF_DIR" output -raw zone; }

ZONES=${ZONES:-"us-east4-c us-east1-b us-east1-c us-east1-d us-central1-a us-central1-b us-central1-c us-west1-a us-west1-b us-west1-c us-west4-a us-west4-c us-east4-a"}

case ${1:?up run sync go status fetch pull down} in
up)
  terraform -chdir="$TF_DIR" init -input=false > /dev/null
  for Z in $ZONES; do
    echo "== trying $Z"
    if terraform -chdir="$TF_DIR" apply -auto-approve -input=false -var zone=$Z -var disk_gb=${DISK_GB:-200}; then
      echo "== VM up in $Z"; exit 0
    fi
    # a failed create can leave a tainted instance in state; clear it before the next zone
    terraform -chdir="$TF_DIR" destroy -auto-approve -input=false -var zone=$Z -target=google_compute_instance.kvx_l4 > /dev/null || true
  done
  echo "== no L4 free in any zone; try again later"; exit 1 ;;
pull)
  # results (json + small files) straight from the bucket; the .pt mappers stay there
  B=$(terraform -chdir="$TF_DIR" output -raw bucket)
  gcloud storage rsync -r -x '.*\.pt$' "gs://$B/runs" runs ;;
down)
  # the VM only; the bucket with mappers and results stays
  terraform -chdir="$TF_DIR" destroy -auto-approve -input=false -var zone=$(zone) -target=google_compute_instance.kvx_l4 ;;
run|sync)
  # working tree (committed + uncommitted, not ignored), without the large .pt files
  git ls-files -co --exclude-standard | grep -v '\.pt$' | grep -v '^runs/' | tar czf /tmp/kvx-repo.tgz -T -
  $G compute scp --zone $(zone) /tmp/kvx-repo.tgz $VM:~
  $G compute ssh --zone $(zone) $VM --command 'mkdir -p ~/kvx && tar xzf ~/kvx-repo.tgz -C ~/kvx'
  # REMOTE picks the job script (default gcp_remote.sh, the 0.6B->4B checks)
  [ "$1" = sync ] || $G compute ssh --zone $(zone) $VM --command \
    "nohup bash ~/kvx/scripts/${REMOTE:-gcp_remote.sh} > ~/run.log 2>&1 < /dev/null &" ;;
go)
  # the remote script waits for this before the evals (time to fix code with 'sync' first)
  $G compute ssh --zone $(zone) $VM --command 'touch ~/go' ;;
status)
  $G compute ssh --zone $(zone) $VM --command 'grep -E "^==|^skip|Error|error|Traceback|ok|A100|L4" ~/run.log | tail -20; echo; tail -c 400 ~/run.log' ;;
fetch)
  R=${RUN_DIR:-runs/gcp_q06_4b}
  mkdir -p $R
  $G compute ssh --zone $(zone) $VM --command "cd ~/kvx && cp ~/run.log $R/run_latest.log && tar czf ~/res.tgz $R/*.json $R/run_latest.log"
  $G compute scp --zone $(zone) $VM:~/res.tgz /tmp/kvx-res.tgz
  tar xzf /tmp/kvx-res.tgz && ls $R ;;
esac
