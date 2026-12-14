#!/usr/bin/env bash
# Invoke inside Google Cloud Shell after extracting the uploaded source archive.
# Dedicated 20-question pilot; never changes existing instances or other projects.
set -euo pipefail
project=dark-autumn-514107-a2
vm=voc-pilot-search-001
zone=us-east4-a
image=pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261029
source_root="$HOME/voc-pilot"
cd "$source_root"
result_dir="$source_root/outputs/gcp-pilot-long20-v2-$(date -u +%Y%m%dT%H%M%SZ)"
[[ ! -e "$result_dir" ]] || { echo 'Choose a fresh output path before rerunning.' >&2; exit 1; }
mkdir -p "$result_dir"
gcloud billing projects describe "$project" --format=json > "$result_dir/billing.json"
python3 - "$result_dir/billing.json" <<'PY'
import json, sys
r=json.load(open(sys.argv[1]))
assert r.get('billingEnabled') and r['billingAccountName']=='billingAccounts/01252D-6FE5F9-E06625', 'Education billing mismatch'
PY
gcloud compute instances list --project="$project" --format=json > "$result_dir/instances_before.json"
python3 - "$result_dir/instances_before.json" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))
assert rows and all(r['name'] in ('voc-pilot-001','voc-pilot-search-001') and r['status']=='TERMINATED' for r in rows), 'Unexpected or running VM'
PY
# Resume one existing T4 Spot only, with a 3h hard runtime ceiling. Include
# previous runs, retained disks and NAT traffic in the cumulative USD 5 limit.
created=false
router_created=false
router=voc-pilot-router
region=us-east4
stop_vm() {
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
trap stop_vm EXIT
gcloud services enable iap.googleapis.com --project="$project"
gcloud compute routers create "$router" --project="$project" --region="$region" --network=default --quiet
router_created=true
gcloud compute routers nats create voc-pilot-nat --router="$router" --project="$project" --region="$region" --nat-custom-subnet-ip-ranges=default --auto-allocate-nat-external-ips --quiet
gcloud compute instances set-scheduling "$vm" --project="$project" --zone="$zone" --max-run-duration=3h --instance-termination-action=STOP --provisioning-model=SPOT --maintenance-policy=TERMINATE --no-restart-on-failure --quiet
gcloud compute instances start "$vm" --project="$project" --zone="$zone" --quiet
created=true
gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result_dir/instance_before.json"
python3 - "$result_dir/instance_before.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); s=r['scheduling']
assert r['machineType'].endswith('/n1-standard-4') and s['provisioningModel']=='SPOT'
assert len(r['guestAccelerators'])==1 and r['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-tesla-t4') and r['guestAccelerators'][0]['acceleratorCount']==1
assert int(s['maxRunDuration']['seconds'])<=10800 and s['instanceTerminationAction']=='STOP', 'Runtime guard missing'
PY
# Package source only: no .git, local credentials, environments or model caches.
tar -czf "$result_dir/source.tar.gz" README.md pyproject.toml voc_baseline voc_controller configs examples tests scripts
for attempt in $(seq 1 20); do
  if gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet --command='true'; then break; fi
  sleep 10
done
gcloud compute scp "$result_dir/source.tar.gz" "$vm:~/source.tar.gz" --project="$project" --zone="$zone" --tunnel-through-iap --quiet
set +e
gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet \
  --command='sudo mkdir -p /opt/voc-pilot && sudo tar -xzf ~/source.tar.gz -C /opt/voc-pilot && sudo env VOC_PILOT_CONFIG=configs/controller_long20_v2.json VOC_PILOT_OUTPUT=outputs/long20-v2-001 VOC_RUN_MINUTES=150 bash /opt/voc-pilot/scripts/gcp_pilot_vm.sh' \
  2>&1 | tee "$result_dir/run.log"
run_code=${PIPESTATUS[0]}
set -e
gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet \
  --command='sudo tar -czf /tmp/voc-results.tar.gz -C /opt/voc-pilot outputs && sudo chmod 644 /tmp/voc-results.tar.gz'
gcloud compute scp "$vm:/tmp/voc-results.tar.gz" "$result_dir/results.tar.gz" --project="$project" --zone="$zone" --tunnel-through-iap --quiet
tar -tzf "$result_dir/results.tar.gz" > "$result_dir/result_files.txt"
printf '%s\n' "$run_code" > "$result_dir/ssh_exit_code.txt"
echo "Results saved to $result_dir; VM is being stopped. Its 100GB boot disk remains for recovery and still has a small storage charge."
exit "$run_code"
