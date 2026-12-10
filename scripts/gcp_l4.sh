#!/usr/bin/env bash
# Run the presentation-day checks (G, A, E from TODO.md) for the 0.6B -> 4B pair on one GCP L4.
# Runs from the laptop. Project cml-hw1 (NYU account); about $1/h on-demand, paid from the trial credit.
# The VM itself is made and destroyed with Terraform (infra/gcp/main.tf). Run from the repo root:
#   bash scripts/gcp_l4.sh up       # terraform apply, trying L4 zones in turn until one is not stocked out
#   bash scripts/gcp_l4.sh down     # terraform destroy: VM and disk deleted, billing stops
#   bash scripts/gcp_l4.sh run      # copy the repo (HEAD) + start scripts/gcp_remote.sh in the background
#   bash scripts/gcp_l4.sh status   # last lines of the remote log
#   bash scripts/gcp_l4.sh fetch    # copy results (json + log, no calib) to runs/gcp_q06_4b/
set -euo pipefail
PROJECT=cml-hw1
VM=kvx-l4
G="gcloud --project $PROJECT --account kp3487@nyu.edu"
TF_DIR=$(cd "$(dirname "$0")/../infra/gcp" && pwd)
zone() { terraform -chdir="$TF_DIR" output -raw zone; }

ZONES="us-east4-c us-east1-b us-east1-c us-east1-d us-central1-a us-central1-b us-central1-c us-west1-a us-west1-b us-west1-c us-west4-a us-west4-c us-east4-a"

case ${1:?up run status fetch down} in
up)
  terraform -chdir="$TF_DIR" init -input=false > /dev/null
  for Z in $ZONES; do
    echo "== trying $Z"
    if terraform -chdir="$TF_DIR" apply -auto-approve -input=false -var zone=$Z; then
      echo "== VM up in $Z"; exit 0
    fi
    # a failed create can leave a tainted instance in state; clear it before the next zone
    terraform -chdir="$TF_DIR" destroy -auto-approve -input=false -var zone=$Z > /dev/null || true
  done
  echo "== no L4 free in any zone; try again later"; exit 1 ;;
down)
  terraform -chdir="$TF_DIR" destroy -auto-approve -input=false -var zone=$(zone) ;;
run)
  git archive --format=tar.gz -o /tmp/kvx-repo.tgz HEAD
  $G compute scp --zone $(zone) /tmp/kvx-repo.tgz scripts/gcp_remote.sh $VM:~
  $G compute ssh --zone $(zone) $VM --command \
    'mkdir -p ~/kvx && tar xzf ~/kvx-repo.tgz -C ~/kvx && cp ~/gcp_remote.sh ~/kvx/scripts/ && nohup bash ~/kvx/scripts/gcp_remote.sh > ~/run.log 2>&1 < /dev/null &' ;;
status)
  $G compute ssh --zone $(zone) $VM --command 'grep -E "^==|^skip|Error|error|Traceback|ok|A100|L4" ~/run.log | tail -20; echo; tail -c 400 ~/run.log' ;;
fetch)
  mkdir -p runs/gcp_q06_4b
  $G compute ssh --zone $(zone) $VM --command 'cd ~/kvx && cp ~/run.log runs/gcp_q06_4b/run.log && tar czf ~/res.tgz runs/gcp_q06_4b/*.json runs/gcp_q06_4b/run.log'
  $G compute scp --zone $(zone) $VM:~/res.tgz /tmp/kvx-res.tgz
  tar xzf /tmp/kvx-res.tgz && ls runs/gcp_q06_4b ;;
esac
