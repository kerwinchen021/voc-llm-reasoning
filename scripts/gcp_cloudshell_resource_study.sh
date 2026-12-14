#!/usr/bin/env bash
# After B/C, run the separate fresh resource cohort under the same USD30 guard.
set -euo pipefail
project=dark-autumn-514107-a2
vm=voc-pilot-search-001
zone=us-east4-a
region=us-east4
router=voc-pilot-router
archive=${VOC_RESOURCE_SOURCE_ARCHIVE:?Missing frozen source bundle}
archive_sha=${VOC_RESOURCE_SOURCE_SHA256:?Missing bundle digest}
previous=${VOC_RESOURCE_PREVIOUS_RESULT:?Missing latest completed allocation}
project_limit=${VOC_PROJECT_TOTAL_LIMIT_USD:-30}
stamp=$(date -u +%Y%m%dT%H%M%SZ)
result="$HOME/voc-resource-study-$stamp"
remote="/opt/voc-pilot/resource-study-$stamp"
mkdir "$result"
printf '%s\n' "$result" > "$HOME/voc-latest-resource-path.txt"
printf '%s\n' "$remote" > "$result/remote_workspace.txt"
gcloud compute instances list --project="$project" --format=json > "$result/instances_before.json"
gcloud compute routers list --project="$project" --format=json > "$result/routers_before.json"
python3 - "$result" "$previous" "$archive" "$archive_sha" "$project_limit" <<'PY'
from datetime import datetime
import hashlib,json,math,sys
from pathlib import Path
p,previous,archive=map(Path,sys.argv[1:4])
limit=int(sys.argv[5]);assert limit in (30,35,45)
ceiling=(limit-10-3)*3600
assert hashlib.sha256(archive.read_bytes()).hexdigest()==sys.argv[4]
rows=json.load(open(p/'instances_before.json'));assert rows and all(r['status']=='TERMINATED' for r in rows)
assert not json.load(open(p/'routers_before.json'))
actual=next(r for r in rows if r['name']=='voc-pilot-search-001')
b=json.load(open(previous/'instance_before.json'));a=json.load(open(previous/'instance_after.json'))
assert a['status']=='TERMINATED' and actual['lastStartTimestamp']==a['lastStartTimestamp']==b['lastStartTimestamp']
assert actual['lastStopTimestamp']==a['lastStopTimestamp'] and actual['id']==a['id']==b['id']
start=datetime.fromisoformat(b['lastStartTimestamp']);stop=datetime.fromisoformat(a['lastStopTimestamp']);assert stop>=start
old=json.load(open(previous/'budget_ledger.json'))
used=old['used_gpu_seconds_before_this_session']+math.ceil((stop-start).total_seconds())
assert 38640<used<ceiling,'Unexpected cumulative allocation; audit before launching'
session_cap=28000 if limit==45 else 14000
maximum=min(session_cap,ceiling-used-120)
json.dump({'project_total_limit_usd':limit,'used_gpu_seconds_before_this_session':used,
 'this_session_max_seconds':maximum,'cumulative_current_round_seconds_ceiling':ceiling,
 'purpose':'fresh_development_resource_grid','archive_sha256':sys.argv[4]},open(p/'budget_ledger.json','w'),indent=2)
(p/'maximum.txt').write_text(str(maximum));(p/'prior.txt').write_text(str(used))
if maximum<7500:(p/'skip_gpu.txt').write_text('Insufficient residual allowance for both initial backbone pilots; no GPU started.\n')
PY
if [[ -f "$result/skip_gpu.txt" ]]; then cat "$result/skip_gpu.txt";exit 0;fi
maximum=$(cat "$result/maximum.txt");prior=$(cat "$result/prior.txt")
started=false;router_created=false
cleanup() {
 code=$?
 trap - EXIT
 if [[ "$started" == true ]]; then
  gcloud compute instances stop "$vm" --project="$project" --zone="$zone" --quiet > "$result/stop.log" 2>&1 || true
  gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result/instance_after.json" || true
 fi
 if [[ "$router_created" == true ]]; then
  gcloud compute routers delete "$router" --project="$project" --region="$region" --quiet > "$result/router-cleanup.log" 2>&1 || true
 fi
 echo "RESOURCE_PARENT=$result exit=$code"
 exit "$code"
}
trap cleanup EXIT
gcloud compute routers create "$router" --project="$project" --region="$region" --network=default --quiet
router_created=true
gcloud compute routers nats create voc-pilot-nat --router="$router" --project="$project" --region="$region" --nat-custom-subnet-ip-ranges=default --auto-allocate-nat-external-ips --quiet
gcloud compute instances set-scheduling "$vm" --project="$project" --zone="$zone" --max-run-duration="${maximum}s" --instance-termination-action=STOP --provisioning-model=SPOT --maintenance-policy=TERMINATE --no-restart-on-failure --quiet
started=true
gcloud compute instances start "$vm" --project="$project" --zone="$zone" --quiet
gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result/instance_before.json"
deadline=$(python3 - "$result/instance_before.json" "$maximum" <<'PY'
from datetime import datetime
import json,sys
r=json.load(open(sys.argv[1]));s=r['scheduling']
assert r['machineType'].endswith('/n1-standard-4') and s['provisioningModel']=='SPOT'
assert len(r['guestAccelerators'])==1 and r['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-tesla-t4')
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
gcloud compute scp "$archive" "$vm:~/voc-resource-source.tar.gz" --zone="$zone" --project="$project" --tunnel-through-iap --quiet > "$result/source-copy.log" 2>&1
set +e
gcloud compute ssh "$vm" --zone="$zone" --project="$project" --tunnel-through-iap --quiet \
 --command="sudo mkdir '$remote' && sudo tar -xzf ~/voc-resource-source.tar.gz -C '$remote' && sudo env VOC_RESOURCE_WORKSPACE='$remote' VOC_DEADLINE_EPOCH='$deadline' VOC_PRIOR_GPU_SECONDS='$prior' VOC_PROJECT_TOTAL_LIMIT_USD='$project_limit' bash '$remote/scripts/gcp_resource_vm.sh'" > "$result/run.log" 2>&1
code=$?
set -e
printf '%s\n' "$code" > "$result/ssh_exit_code.txt"
gcloud compute ssh "$vm" --zone="$zone" --project="$project" --tunnel-through-iap --quiet \
 --command="sudo tar -czf /tmp/voc-resource-results.tar.gz -C '$remote' outputs/resource-study-001 && sudo chmod 644 /tmp/voc-resource-results.tar.gz" > "$result/archive.log" 2>&1
gcloud compute scp "$vm:/tmp/voc-resource-results.tar.gz" "$result/results.tar.gz" --zone="$zone" --project="$project" --tunnel-through-iap --quiet >> "$result/archive.log" 2>&1
exit "$code"
