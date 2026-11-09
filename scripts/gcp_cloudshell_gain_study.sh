#!/usr/bin/env bash
# Total USD20: reserve prior USD10 + current USD10 (8 GPU hours + USD2).
set -euo pipefail
project=dark-autumn-514107-a2
vm=voc-pilot-search-001
zone=us-east4-a
region=us-east4
router=voc-pilot-router
cd "$HOME/voc-pilot"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
result_dir="$HOME/voc-pilot/outputs/gcp-gain-$stamp"
remote_workspace="/opt/voc-pilot/gain-study-$stamp"
mkdir -p "$result_dir"
printf '%s\n' "$remote_workspace" > "$result_dir/remote_workspace.txt"
gcloud billing projects describe "$project" --format=json > "$result_dir/billing.json"
gcloud compute instances list --project="$project" --format=json > "$result_dir/instances_before.json"
gcloud compute routers list --project="$project" --format=json > "$result_dir/routers_before.json"
python3 - "$result_dir" <<'PY'
import json,sys
from datetime import datetime
from pathlib import Path
p=Path(sys.argv[1]);b=json.load(open(p/'billing.json'))
assert b.get('billingEnabled') and b['billingAccountName']=='billingAccounts/01252D-6FE5F9-E06625'
rows=json.load(open(p/'instances_before.json'))
assert rows and all(r['name'] in ('voc-pilot-001','voc-pilot-search-001') and r['status']=='TERMINATED' for r in rows)
assert not json.load(open(p/'routers_before.json'))
t4=next(r for r in rows if r['name']=='voc-pilot-search-001')
actual=datetime.fromisoformat(t4['lastStartTimestamp'].replace('Z','+00:00'))
assert actual==datetime.fromisoformat('2026-11-09T05:01:25.234+00:00'), 'Intervening run: audit cumulative budget first'
PY
created=false
router_created=false
cleanup() {
  code=$?
  trap - EXIT
  if [[ "$created" == true ]]; then
    gcloud compute instances stop "$vm" --project="$project" --zone="$zone" --quiet || true
    gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result_dir/instance_after.json" || true
  fi
  if [[ "$router_created" == true ]]; then
    gcloud compute routers delete "$router" --project="$project" --region="$region" --quiet || true
  fi
  exit "$code"
}
trap cleanup EXIT
sha256sum SOURCE_COMMIT configs/controller_gain*.json examples/cohorts/gain-*/{manifest.json,*.jsonl} > "$result_dir/frozen_inputs.sha256"
tar --exclude='._*' --exclude='__pycache__' --exclude='*.pyc' -czf "$result_dir/source.tar.gz" SOURCE_COMMIT README.md pyproject.toml voc_baseline voc_controller configs examples tests scripts artifacts
gcloud compute routers create "$router" --project="$project" --region="$region" --network=default --quiet
router_created=true
gcloud compute routers nats create voc-pilot-nat --router="$router" --project="$project" --region="$region" --nat-custom-subnet-ip-ranges=default --auto-allocate-nat-external-ips --quiet
gcloud compute instances set-scheduling "$vm" --project="$project" --zone="$zone" --max-run-duration=8h --instance-termination-action=STOP --provisioning-model=SPOT --maintenance-policy=TERMINATE --no-restart-on-failure --quiet
created=true
gcloud compute instances start "$vm" --project="$project" --zone="$zone" --quiet
gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result_dir/instance_before.json"
deadline=$(python3 - "$result_dir/instance_before.json" <<'PY'
import json,sys
from datetime import datetime
r=json.load(open(sys.argv[1]));s=r['scheduling']
assert r['machineType'].endswith('/n1-standard-4') and s['provisioningModel']=='SPOT'
assert len(r['guestAccelerators'])==1 and r['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-tesla-t4')
assert int(s['maxRunDuration']['seconds'])<=28800 and s['instanceTerminationAction']=='STOP'
print(int(datetime.fromisoformat(r['lastStartTimestamp'].replace('Z','+00:00')).timestamp())+28200)
PY
)
for attempt in $(seq 1 20); do
  if gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet --command='true'; then break; fi
  sleep 10
done
gcloud compute scp "$result_dir/source.tar.gz" "$vm:~/gain-source.tar.gz" --project="$project" --zone="$zone" --tunnel-through-iap --quiet
set +e
gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet \
  --command="sudo mkdir '$remote_workspace' && sudo tar -xzf ~/gain-source.tar.gz -C '$remote_workspace' && sudo env VOC_STUDY_WORKSPACE='$remote_workspace' VOC_DEADLINE_EPOCH='$deadline' bash '$remote_workspace/scripts/gcp_gain_vm.sh'" 2>&1 | tee "$result_dir/run.log"
run_code=${PIPESTATUS[0]}
set -e
gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet \
  --command="sudo tar -czf /tmp/voc-gain-results.tar.gz -C '$remote_workspace' outputs/gain-study-001 && sudo chmod 644 /tmp/voc-gain-results.tar.gz"
gcloud compute scp "$vm:/tmp/voc-gain-results.tar.gz" "$result_dir/results.tar.gz" --project="$project" --zone="$zone" --tunnel-through-iap --quiet
printf '%s\n' "$run_code" > "$result_dir/ssh_exit_code.txt"
echo "GAIN_RESULTS_SAVED=$result_dir; stopping VM and removing temporary NAT."
exit "$run_code"
