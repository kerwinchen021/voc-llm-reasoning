#!/usr/bin/env bash
# Invoke inside Google Cloud Shell after extracting the uploaded source archive.
# Training-repeat investment study, cumulative NEW USD 5 / 3h GPU envelope.
set -euo pipefail
project=dark-autumn-514107-a2
vm=voc-pilot-search-001
zone=us-east4-a
image=pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261029
source_root="$HOME/voc-pilot"
cd "$source_root"
result_dir="$source_root/outputs/gcp-repeat4-$(date -u +%Y%m%dT%H%M%SZ)"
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
# Resume the existing T4 only after the primary comparison has stopped. Include
# this new run, retained-disk runtime and NAT traffic in the NEW USD 5 allowance.
# Cumulative planning envelope across BOTH runs: 3h * USD 1/h + USD 2 reserve.
# This is a time-based guard, not a real-time invoice cap; billing is delayed.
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
# Freeze inputs before any GPU starts.
sha256sum -c scripts/extend20_interventions.sha256
sha256sum configs/controller_extend20*.json artifacts/long20-v2-20261109/collection/{manifest.json,states.jsonl,rollouts.jsonl} > "$result_dir/frozen_inputs.sha256"
gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result_dir/prior_instance.json"
python3 - "$result_dir/prior_instance.json" "$result_dir/budget_guard.json" > "$result_dir/max_seconds.txt" <<'BUDGET'
import json,sys,math
from datetime import datetime
r=json.load(open(sys.argv[1]))
start=datetime.fromisoformat(r['lastStartTimestamp'].replace('Z','+00:00'))
stop=datetime.fromisoformat(r['lastStopTimestamp'].replace('Z','+00:00'))
expected=datetime.fromisoformat('2026-11-09T02:47:42.078+00:00')
assert start==expected and r['status']=='TERMINATED', 'Unexpected preceding run; audit budget first'
assert stop>=start, 'Stale stop timestamp; wait before auditing the remaining budget'
spent=math.ceil((stop-start).total_seconds())
remaining=min(5400,10800-spent-120)
assert remaining>=3000, 'Insufficient protected time for the repeat extension'
target=4 if remaining>=4800 else 3
run_minutes=min(70 if target==4 else 40,remaining//60-15)
guest_minutes=remaining//60-5
json.dump({'new_budget_usd':5,'primary_runtime_seconds':spent,'secondary_max_seconds':remaining,
           'target_repeats':target,'run_minutes':run_minutes,'guest_minutes':guest_minutes,
           'cumulative_gpu_seconds_ceiling':10800,'safety_seconds':120,'noncompute_reserve_usd':2,
           'note':'Time-based envelope at conservative USD1/h; not a real-time invoice cap'},open(sys.argv[2],'w'),indent=2)
print(remaining,target,run_minutes,guest_minutes)
BUDGET
read -r max_seconds repeat_target run_minutes guest_minutes < "$result_dir/max_seconds.txt"
gcloud compute routers list --project="$project" --format=json > "$result_dir/routers_before.json"
python3 - "$result_dir/routers_before.json" <<'PY'
import json,sys
assert not json.load(open(sys.argv[1])), 'Unexpected existing router; refuse to alter it'
PY
gcloud services enable iap.googleapis.com --project="$project"
gcloud compute routers create "$router" --project="$project" --region="$region" --network=default --quiet
router_created=true
gcloud compute routers nats create voc-pilot-nat --router="$router" --project="$project" --region="$region" --nat-custom-subnet-ip-ranges=default --auto-allocate-nat-external-ips --quiet
gcloud compute instances set-scheduling "$vm" --project="$project" --zone="$zone" --max-run-duration="${max_seconds}s" --instance-termination-action=STOP --provisioning-model=SPOT --maintenance-policy=TERMINATE --no-restart-on-failure --quiet
created=true
gcloud compute instances start "$vm" --project="$project" --zone="$zone" --quiet
gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result_dir/instance_before.json"
python3 - "$result_dir/instance_before.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); s=r['scheduling']
assert r['machineType'].endswith('/n1-standard-4') and s['provisioningModel']=='SPOT'
assert len(r['guestAccelerators'])==1 and r['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-tesla-t4') and r['guestAccelerators'][0]['acceleratorCount']==1
assert int(s['maxRunDuration']['seconds'])<=5400 and s['instanceTerminationAction']=='STOP', 'Runtime guard missing'
PY
# Package source only: no .git, local credentials, environments or model caches.
tar --exclude='._*' --exclude='__pycache__' --exclude='*.pyc' -czf "$result_dir/source.tar.gz" README.md pyproject.toml voc_baseline voc_controller configs examples tests scripts artifacts
for attempt in $(seq 1 20); do
  if gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet --command='true'; then break; fi
  sleep 10
done
gcloud compute scp "$result_dir/source.tar.gz" "$vm:~/source.tar.gz" --project="$project" --zone="$zone" --tunnel-through-iap --quiet
set +e
gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet \
  --command="sudo test ! -e /opt/voc-pilot/voc_controller-before-repeat-investment && sudo test ! -e /opt/voc-pilot/voc_baseline-before-repeat-investment && sudo mv /opt/voc-pilot/voc_controller /opt/voc-pilot/voc_controller-before-repeat-investment && sudo mv /opt/voc-pilot/voc_baseline /opt/voc-pilot/voc_baseline-before-repeat-investment && sudo tar -xzf ~/source.tar.gz -C /opt/voc-pilot && sudo env VOC_REPEAT_TARGET=$repeat_target VOC_RUN_MINUTES=$run_minutes VOC_GUEST_MINUTES=$guest_minutes bash /opt/voc-pilot/scripts/gcp_extend_vm.sh" \
  2>&1 | tee "$result_dir/run.log"
run_code=${PIPESTATUS[0]}
set -e
gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet \
  --command='sudo tar -czf /tmp/voc-repeat4-results.tar.gz -C /opt/voc-pilot outputs/repeat4-investment-001 && sudo chmod 644 /tmp/voc-repeat4-results.tar.gz'
gcloud compute scp "$vm:/tmp/voc-repeat4-results.tar.gz" "$result_dir/results.tar.gz" --project="$project" --zone="$zone" --tunnel-through-iap --quiet
tar -tzf "$result_dir/results.tar.gz" > "$result_dir/result_files.txt"
printf '%s\n' "$run_code" > "$result_dir/ssh_exit_code.txt"
echo "Results saved to $result_dir; VM is being stopped. Its 100GB boot disk remains for recovery and still has a small storage charge."
exit "$run_code"
