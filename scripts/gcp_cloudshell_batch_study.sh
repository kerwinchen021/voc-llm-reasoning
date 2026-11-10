#!/usr/bin/env bash
# New batch-control study under the unchanged cumulative USD45 allowance.
set -euo pipefail
project=dark-autumn-514107-a2
vm=${VOC_BATCH_VM:-voc-pilot-search-001}
zone=${VOC_BATCH_ZONE:-us-east4-a}
profile=${VOC_BATCH_PROFILE:-t4-east4}
provisioning=STANDARD
queue_reserve=0
case "$profile" in
 t4-east4) region=us-east4;machine=n1-standard-4;accelerator=nvidia-tesla-t4;gpu_label='NVIDIA T4';price_file=STANDARD_PRICE_BEFORE_VERIFIED.json;create_flags=(--machine-type=n1-standard-4 --accelerator=type=nvidia-tesla-t4,count=1);;
 t4-central1) region=us-central1;machine=n1-standard-4;accelerator=nvidia-tesla-t4;gpu_label='NVIDIA T4';price_file=T4_CENTRAL1_PRICE_BEFORE_VERIFIED.json;create_flags=(--machine-type=n1-standard-4 --accelerator=type=nvidia-tesla-t4,count=1);;
 t4-central1-small) region=us-central1;machine=n1-highmem-2;accelerator=nvidia-tesla-t4;gpu_label='NVIDIA T4';price_file=T4_CENTRAL1_SMALL_PRICE_BEFORE_VERIFIED.json;create_flags=(--machine-type=n1-highmem-2 --accelerator=type=nvidia-tesla-t4,count=1);;
 t4-west1) region=us-west1;machine=n1-standard-4;accelerator=nvidia-tesla-t4;gpu_label='NVIDIA T4';price_file=T4_WEST1_PRICE_BEFORE_VERIFIED.json;create_flags=(--machine-type=n1-standard-4 --accelerator=type=nvidia-tesla-t4,count=1);;
 t4-central1-flex) region=us-central1;machine=n1-standard-4;accelerator=nvidia-tesla-t4;gpu_label='NVIDIA T4';price_file=T4_CENTRAL1_FLEX_PRICE_BEFORE_VERIFIED.json;provisioning=FLEX_START;queue_reserve=1800;create_flags=(--machine-type=n1-standard-4 --accelerator=type=nvidia-tesla-t4,count=1 --request-valid-for-duration=900s);;
 l4-central1) region=us-central1;machine=g2-standard-4;accelerator=nvidia-l4;gpu_label='NVIDIA L4';price_file=L4_PRICE_BEFORE_VERIFIED.json;create_flags=(--machine-type=g2-standard-4);;
 l4-east1) region=us-east1;machine=g2-standard-4;accelerator=nvidia-l4;gpu_label='NVIDIA L4';price_file=L4_EAST1_PRICE_BEFORE_VERIFIED.json;create_flags=(--machine-type=g2-standard-4);;
 l4-west1) region=us-west1;machine=g2-standard-4;accelerator=nvidia-l4;gpu_label='NVIDIA L4';price_file=L4_WEST1_PRICE_BEFORE_VERIFIED.json;create_flags=(--machine-type=g2-standard-4);;
 *) echo 'Unregistered machine/price profile';exit 1;;
esac
[[ "$zone" == "$region"-* ]]
disk_scope=${VOC_BATCH_DISK_SCOPE:-zonal}
[[ "$disk_scope" == zonal || "$disk_scope" == regional ]]
router=voc-pilot-router
archive=${VOC_BATCH_SOURCE_ARCHIVE:?Missing frozen batch source bundle}
archive_sha=${VOC_BATCH_SOURCE_SHA256:?Missing bundle digest}
previous=${VOC_BATCH_PREVIOUS_RESULT:?Missing latest completed allocation}
project_limit=${VOC_PROJECT_TOTAL_LIMIT_USD:-45}
stamp=$(date -u +%Y%m%dT%H%M%SZ)
result="$HOME/voc-batch-study-$stamp"
remote="/opt/voc-pilot/batch-study-$stamp"
mkdir "$result"
printf '%s\n' "$result" > "$HOME/voc-latest-batch-path.txt"
printf '%s\n' "$remote" > "$result/remote_workspace.txt"
gcloud compute instances list --project="$project" --format=json > "$result/instances_before.json"
gcloud compute routers list --project="$project" --format=json > "$result/routers_before.json"
PYTHONPATH="$(dirname "$0")/..${PYTHONPATH:+:$PYTHONPATH}" python3 - "$result" "$previous" "$archive" "$archive_sha" "$project_limit" "${VOC_BATCH_ALLOCATION_SESSIONS:-}" "$(dirname "$0")/../artifacts/batch-voc-20261110/$price_file" "$region" "$gpu_label" "$provisioning" "$queue_reserve" <<'PY'
from datetime import datetime
import hashlib,json,math,sys
from pathlib import Path
p,previous,archive=map(Path,sys.argv[1:4])
limit=int(sys.argv[5]);assert limit==45
ceiling=(limit-10-3)*3600
assert hashlib.sha256(archive.read_bytes()).hexdigest()==sys.argv[4]
price=json.load(open(sys.argv[7]));assert price['status']=='passed' and price['region']==sys.argv[8] and price['gpu_model']==sys.argv[9] and price['gpu_cpu_memory_usd_per_hour']<1 and price['provisioning_model']==sys.argv[10]
queue_reserve=int(sys.argv[11]);assert queue_reserve==(1800 if sys.argv[10]=='FLEX_START' else 0)
rows=json.load(open(p/'instances_before.json'));assert rows and all(r['status']=='TERMINATED' for r in rows)
assert not json.load(open(p/'routers_before.json'))
if sys.argv[6]:
 from scripts.audit_budget_allocation import audit
 allocation=audit(json.load(open(sys.argv[6])),project_limit_usd=45)
 used=allocation['cumulative_current_round_rounded_seconds']
 (p/'prior_allocation_audit.json').write_text(json.dumps(allocation,indent=2)+'\n')
else:
 actual=next(r for r in rows if r['name']=='voc-pilot-search-001')
 b=json.load(open(previous/'instance_before.json'));a=json.load(open(previous/'instance_after.json'))
 assert a['status']=='TERMINATED' and actual['lastStartTimestamp']==a['lastStartTimestamp']==b['lastStartTimestamp']
 assert actual['lastStopTimestamp']==a['lastStopTimestamp'] and actual['id']==a['id']==b['id']
 start=datetime.fromisoformat(b['lastStartTimestamp']);stop=datetime.fromisoformat(a['lastStopTimestamp']);assert stop>=start
 old=json.load(open(previous/'budget_ledger.json'))
 used=old['used_gpu_seconds_before_this_session']+math.ceil((stop-start).total_seconds())
assert 66792<=used<ceiling,'Unexpected cumulative allocation; audit before launching'
session_cap=36000
maximum=min(session_cap,ceiling-used-queue_reserve-120)
json.dump({'project_total_limit_usd':limit,'used_gpu_seconds_before_this_session':used,
 'this_session_max_seconds':maximum+queue_reserve,'provider_running_seconds_limit':maximum,
 'pending_request_planning_reserve_seconds':queue_reserve,'cumulative_current_round_seconds_ceiling':ceiling,
 'purpose':'batch_aware_voc_training_and_fresh_evaluation','archive_sha256':sys.argv[4]},open(p/'budget_ledger.json','w'),indent=2)
(p/'maximum.txt').write_text(str(maximum));(p/'prior.txt').write_text(str(used))
if maximum<7500:(p/'skip_gpu.txt').write_text('Insufficient residual allowance for protected batch study; no GPU started.\n')
PY
if [[ -f "$result/skip_gpu.txt" ]]; then cat "$result/skip_gpu.txt";exit 0;fi
maximum=$(cat "$result/maximum.txt");prior=$(cat "$result/prior.txt")
started=false;router_created=false
cleanup() {
 code=$?
 trap - EXIT
 if [[ "$code" -eq 0 && "$started" == true ]]; then
  if [[ ! -s "$result/instance_before.json" || ! -s "$result/ssh_exit_code.txt" || ! -s "$result/results.tar.gz" ]]; then code=1;fi
 fi
 if [[ "$started" == true ]]; then
  if [[ "$provisioning" == FLEX_START && ! -s "$result/instance_before.json" ]]; then
   gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result/cancel_instance_before.json" 2> "$result/cancel-describe.log" || true
   if python3 - "$result/cancel_instance_before.json" <<'PY'
import json,sys
try:r=json.load(open(sys.argv[1]))
except (OSError,ValueError):sys.exit(1)
sys.exit(0 if r.get('status')=='RUNNING' and r.get('lastStartTimestamp') else 1)
PY
   then
    cp "$result/cancel_instance_before.json" "$result/instance_before.json"
    gcloud compute instances stop "$vm" --project="$project" --zone="$zone" --quiet > "$result/stop.log" 2>&1 || true
    gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result/instance_after.json" || true
   else
    # Delete pending requests so they cannot allocate after the parent exits.
    gcloud compute instances delete "$vm" --project="$project" --zone="$zone" --keep-disks=all --quiet > "$result/cancel-request.log" 2>&1 || true
    gcloud compute instances list --project="$project" --format=json > "$result/cancel_instances_after.json" || true
   fi
  else
   gcloud compute instances stop "$vm" --project="$project" --zone="$zone" --quiet > "$result/stop.log" 2>&1 || true
   gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result/instance_after.json" || true
  fi
 fi
 if [[ "$router_created" == true ]]; then
  gcloud compute routers delete "$router" --project="$project" --region="$region" --quiet > "$result/router-cleanup.log" 2>&1 || true
 fi
 echo "BATCH_PARENT=$result exit=$code"
 exit "$code"
}
trap cleanup EXIT
gcloud compute routers create "$router" --project="$project" --region="$region" --network=default --quiet
router_created=true
gcloud compute routers nats create voc-pilot-nat --router="$router" --project="$project" --region="$region" --nat-custom-subnet-ip-ranges=default --auto-allocate-nat-external-ips --quiet
if [[ -n "${VOC_BATCH_CREATE_BOOT_DISK:-}" ]]; then
 started=true
 gcloud compute instances create "$vm" --project="$project" --zone="$zone" "${create_flags[@]}" \
  --disk="name=$VOC_BATCH_CREATE_BOOT_DISK,scope=$disk_scope,boot=yes,auto-delete=no" \
  --no-address --network=default --tags=voc-pilot --no-service-account --no-scopes --shielded-integrity-monitoring \
  --max-run-duration="${maximum}s" --instance-termination-action=STOP --provisioning-model="$provisioning" \
  --maintenance-policy=TERMINATE --no-restart-on-failure --quiet
else
 gcloud compute instances set-scheduling "$vm" --project="$project" --zone="$zone" --max-run-duration="${maximum}s" --instance-termination-action=STOP --provisioning-model=STANDARD --no-preemptible --maintenance-policy=TERMINATE --no-restart-on-failure --quiet
 started=true
 gcloud compute instances start "$vm" --project="$project" --zone="$zone" --quiet
fi
if [[ "$provisioning" == FLEX_START ]]; then
 PYTHONPATH="$(dirname "$0")/..${PYTHONPATH:+:$PYTHONPATH}" python3 -m scripts.wait_flex_instance --project="$project" --vm="$vm" --zone="$zone" --seconds=1020 --output="$result/instance_before.json"
else
 gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result/instance_before.json"
fi
deadline=$(python3 - "$result/instance_before.json" "$maximum" "$machine" "$accelerator" "$provisioning" <<'PY'
from datetime import datetime
import json,sys
r=json.load(open(sys.argv[1]));s=r['scheduling']
assert r['status']=='RUNNING' and r['machineType'].endswith('/'+sys.argv[3]) and s['provisioningModel']==sys.argv[5] and not s.get('preemptible',False)
assert len(r['guestAccelerators'])==1 and r['guestAccelerators'][0]['acceleratorType'].endswith('/'+sys.argv[4]) and r['guestAccelerators'][0]['acceleratorCount']==1
assert int(s['maxRunDuration']['seconds'])<=int(sys.argv[2]) and s['instanceTerminationAction']=='STOP'
print(int(datetime.fromisoformat(r['lastStartTimestamp']).timestamp())+int(sys.argv[2])-600)
PY
)
ready=false
for attempt in $(seq 1 12); do
 if gcloud compute ssh "$vm" --zone="$zone" --project="$project" --tunnel-through-iap --quiet --command='true' > "$result/connection.log" 2>&1;then ready=true;break;fi
 sleep 5
done
[[ "$ready" == true ]]
if [[ -n "${VOC_RECOVER_BATCH_WORKSPACE:-}" ]]; then
 gcloud compute ssh "$vm" --zone="$zone" --project="$project" --tunnel-through-iap --quiet \
  --command="sudo tar -czf /tmp/voc-batch-interrupted-results.tar.gz -C '$VOC_RECOVER_BATCH_WORKSPACE' outputs/batch-study-001 && sudo chmod 644 /tmp/voc-batch-interrupted-results.tar.gz" > "$result/previous-archive.log" 2>&1
 gcloud compute scp "$vm:/tmp/voc-batch-interrupted-results.tar.gz" "$result/interrupted_previous_results.tar.gz" --zone="$zone" --project="$project" --tunnel-through-iap --quiet >> "$result/previous-archive.log" 2>&1
fi
gcloud compute scp "$archive" "$vm:~/voc-batch-source.tar.gz" --zone="$zone" --project="$project" --tunnel-through-iap --quiet > "$result/source-copy.log" 2>&1
set +e
gcloud compute ssh "$vm" --zone="$zone" --project="$project" --tunnel-through-iap --quiet \
 --command="sudo mkdir '$remote' && sudo tar -xzf ~/voc-batch-source.tar.gz -C '$remote' && sudo env VOC_BATCH_WORKSPACE='$remote' VOC_BATCH_PROVISIONING_MODEL='$provisioning' VOC_BATCH_GPU_LABEL='$gpu_label' VOC_BATCH_VERIFIED_PRICE='$price_file' VOC_DEADLINE_EPOCH='$deadline' VOC_PRIOR_GPU_SECONDS='$prior' VOC_PROJECT_TOTAL_LIMIT_USD='$project_limit' bash '$remote/scripts/gcp_batch_vm.sh'" > "$result/run.log" 2>&1
code=$?
set -e
printf '%s\n' "$code" > "$result/ssh_exit_code.txt"
gcloud compute ssh "$vm" --zone="$zone" --project="$project" --tunnel-through-iap --quiet \
 --command="sudo tar -czf /tmp/voc-batch-results.tar.gz -C '$remote' outputs/batch-study-001 && sudo chmod 644 /tmp/voc-batch-results.tar.gz" > "$result/archive.log" 2>&1
gcloud compute scp "$vm:/tmp/voc-batch-results.tar.gz" "$result/results.tar.gz" --zone="$zone" --project="$project" --tunnel-through-iap --quiet >> "$result/archive.log" 2>&1
exit "$code"
