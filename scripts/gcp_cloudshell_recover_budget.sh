#!/usr/bin/env bash
# Recover the unchanged primary after Spot preemption; no new fitting or NAT.
set -euo pipefail
project=dark-autumn-514107-a2
vm=voc-pilot-search-001
zone=us-east4-a
archive=${VOC_RECOVERY_SOURCE_ARCHIVE:?Missing registered source archive}
archive_sha=${VOC_RECOVERY_SOURCE_SHA256:?Missing archive digest}
commit=${VOC_RECOVERY_COMMIT:?Missing registered recovery commit}
previous=${VOC_RECOVERY_PREVIOUS_RESULT:?Missing actual previous allocation}
origin=/opt/voc-pilot/budget-large-20261109T212758Z/outputs/budget-large-001
stamp=$(date -u +%Y%m%dT%H%M%SZ)
result="$HOME/voc-budget-recovery-$stamp"
remote="/opt/voc-pilot/budget-recovery-$stamp"
mkdir "$result"
printf '%s\n' "$result" > "$HOME/voc-latest-recovery-path.txt"
printf '%s\n' "$remote" > "$result/remote_workspace.txt"
gcloud compute instances list --project="$project" --format=json > "$result/instances_before.json"
gcloud compute routers list --project="$project" --format=json > "$result/routers_before.json"
python3 - "$result" "$previous" "$archive" "$archive_sha" "$commit" <<'PY'
import hashlib,json,math,sys
from datetime import datetime
from pathlib import Path
p,previous,archive=map(Path,sys.argv[1:4]);sha,commit=sys.argv[4:6]
assert len(commit)==40 and hashlib.sha256(archive.read_bytes()).hexdigest()==sha
secondary=Path.home()/'full-budget-secondary-161c8e8.tar.gz'
assert hashlib.sha256(secondary.read_bytes()).hexdigest()=='7eb48697f5a8f4d6de4fe73583abbaa44ff6c280d28bbdfad58a795e40a3f8a8'
rows=json.load(open(p/'instances_before.json'))
assert rows and all(r['status']=='TERMINATED' for r in rows)
assert not json.load(open(p/'routers_before.json'))
actual=next(r for r in rows if r['name']=='voc-pilot-search-001')
before=json.load(open(previous/'instance_before.json'));after=json.load(open(previous/'instance_after.json'))
start=datetime.fromisoformat(before['lastStartTimestamp']);stop=datetime.fromisoformat(after['lastStopTimestamp'])
assert after['status']=='TERMINATED' and actual['lastStartTimestamp']==after['lastStartTimestamp']
assert actual['lastStopTimestamp']==after['lastStopTimestamp'] and stop>=start
ledger=json.load(open(previous/'budget_ledger.json'))
used=ledger['used_gpu_seconds_before_this_session']+math.ceil((stop-start).total_seconds())
assert used==38640, 'Audit any intervening session before recovery'
maximum=min(10000,61200-used-120)
assert maximum>=9000,'Insufficient time for registered recovery'
json.dump({'project_total_limit_usd':30,'used_gpu_seconds_before_this_session':used,
 'this_session_max_seconds':maximum,'cumulative_current_round_seconds_ceiling':61200,
 'purpose':'frozen_primary_recovery','registered_commit':commit,'archive_sha256':sha},
 open(p/'budget_ledger.json','w'),indent=2)
(p/'maximum.txt').write_text(str(maximum))
PY
maximum=$(cat "$result/maximum.txt")
started=false
cleanup() {
 code=$?
 trap - EXIT
 if [[ "$started" == true ]]; then
  gcloud compute instances stop "$vm" --zone="$zone" --project="$project" --quiet > "$result/stop.log" 2>&1 || true
  gcloud compute instances describe "$vm" --zone="$zone" --project="$project" --format=json > "$result/instance_after.json" || true
 fi
 echo "RECOVERY_PARENT=$result exit=$code"
 exit "$code"
}
trap cleanup EXIT
gcloud compute instances set-scheduling "$vm" --zone="$zone" --project="$project" --max-run-duration="${maximum}s" --instance-termination-action=STOP --provisioning-model=SPOT --maintenance-policy=TERMINATE --no-restart-on-failure --quiet
started=true
gcloud compute instances start "$vm" --zone="$zone" --project="$project" --quiet
gcloud compute instances describe "$vm" --zone="$zone" --project="$project" --format=json > "$result/instance_before.json"
deadline=$(python3 - "$result/instance_before.json" "$maximum" <<'PY'
import json,sys
from datetime import datetime
r=json.load(open(sys.argv[1]));s=r['scheduling']
assert r['machineType'].endswith('/n1-standard-4') and s['provisioningModel']=='SPOT'
assert len(r['guestAccelerators'])==1 and r['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-tesla-t4')
assert int(s['maxRunDuration']['seconds'])<=int(sys.argv[2]) and s['instanceTerminationAction']=='STOP'
print(int(datetime.fromisoformat(r['lastStartTimestamp']).timestamp())+int(sys.argv[2])-600)
PY
)
ready=false
for attempt in $(seq 1 12); do
 if gcloud compute ssh "$vm" --zone="$zone" --project="$project" --tunnel-through-iap --quiet --command='true' > "$result/connection.log" 2>&1; then ready=true; break; fi
 sleep 5
done
[[ "$ready" == true ]]
gcloud compute scp "$archive" "$vm:~/voc-recovery-source.tar.gz" --zone="$zone" --project="$project" --tunnel-through-iap --quiet > "$result/copy-source.log" 2>&1
gcloud compute scp "$HOME/full-budget-secondary-161c8e8.tar.gz" "$vm:~/voc-recovery-secondary.tar.gz" --zone="$zone" --project="$project" --tunnel-through-iap --quiet >> "$result/copy-source.log" 2>&1
# The actor's original workspace is never edited. The new wrapper imports only
# the same frozen core/helpers and reads the original immutable models/prefixes.
set +e
gcloud compute ssh "$vm" --zone="$zone" --project="$project" --tunnel-through-iap --quiet \
 --command="sudo mkdir '$remote' && sudo tar -xzf ~/voc-recovery-source.tar.gz -C '$remote' && sudo cp ~/voc-recovery-secondary.tar.gz '$remote/secondary-models.tar.gz' && sudo env VOC_RECOVERY_WORKSPACE='$remote' VOC_RECOVERY_ORIGIN='$origin' VOC_RECOVERY_COMMIT='$commit' VOC_DEADLINE_EPOCH='$deadline' bash '$remote/scripts/gcp_recover_budget_vm.sh'" > "$result/run.log" 2>&1
code=$?
set -e
printf '%s\n' "$code" > "$result/ssh_exit_code.txt"
# Preserve even an unsuccessful segment for another structural-only recovery.
gcloud compute ssh "$vm" --zone="$zone" --project="$project" --tunnel-through-iap --quiet \
 --command="sudo tar -czf /tmp/voc-recovery-segment.tar.gz -C '$remote' outputs/recovery-segment-001 && sudo chmod 644 /tmp/voc-recovery-segment.tar.gz" > "$result/archive.log" 2>&1
gcloud compute scp "$vm:/tmp/voc-recovery-segment.tar.gz" "$result/segment.tar.gz" --zone="$zone" --project="$project" --tunnel-through-iap --quiet >> "$result/archive.log" 2>&1
if [[ "$code" == 0 ]]; then
 gcloud compute ssh "$vm" --zone="$zone" --project="$project" --tunnel-through-iap --quiet \
  --command="sudo tar -czf /tmp/voc-recovered-primary.tar.gz -C '$remote' outputs/budget-large-001 && sudo chmod 644 /tmp/voc-recovered-primary.tar.gz" >> "$result/archive.log" 2>&1
 gcloud compute scp "$vm:/tmp/voc-recovered-primary.tar.gz" "$result/results.tar.gz" --zone="$zone" --project="$project" --tunnel-through-iap --quiet >> "$result/archive.log" 2>&1
fi
exit "$code"
