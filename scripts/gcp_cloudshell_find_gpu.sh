#!/usr/bin/env bash
# Invoke inside Google Cloud Shell after extracting the uploaded source archive.
# Dedicated 20-question pilot; never changes existing instances or other projects.
set -euo pipefail
project=dark-autumn-514107-a2
vm=voc-pilot-search-001
image=pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261029
source_root="$HOME/voc-pilot"
cd "$source_root"
result_dir="$source_root/outputs/gcp-pilot-search-$(date -u +%Y%m%dT%H%M%SZ)"
[[ ! -e "$result_dir" ]] || { echo 'Choose a fresh output path before rerunning.' >&2; exit 1; }
mkdir -p "$result_dir"
exec > >(tee -a "$result_dir/deploy.log") 2>&1
date -u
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
assert all(r['name']=='voc-pilot-001' and r['status']=='TERMINATED' for r in rows), 'Unexpected VM; refuse concurrent compute'
PY
# Selected hardware uses a 2h cloud runtime ceiling. Include CPU, GPU, NAT,
# disk, previous attempt runtime and transfers in the cumulative $5 pilot budget.
# No reservations or commitments; failed capacity attempts run sequentially.
created=false
router_created=false
router=voc-pilot-router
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
# Discover supported GPU locations from Compute Engine, then allocate sequentially.
# Networks/NAT are created only after allocation succeeds.
gcloud compute accelerator-types list --project="$project" --format=json > "$result_dir/accelerators.json"
python3 - "$result_dir/accelerators.json" > "$result_dir/candidates.tsv" <<'CANDIDATES'
import json,sys
regions=['us-east4','us-west4','us-south1','europe-west4','europe-west1','us-east1','us-central1','us-west1','us-west2','us-west3','europe-west2','europe-west3']
rows=json.load(open(sys.argv[1]))
for region in regions:
    for gpu in ['nvidia-l4','nvidia-tesla-t4']:
        zones=sorted({r['zone'].split('/')[-1] for r in rows if r['name']==gpu and r['zone'].split('/')[-1].rsplit('-',1)[0]==region})
        for mode in ['STANDARD','SPOT']:
            for zone in zones:
                print(region,zone,gpu,mode,sep='\t')
CANDIDATES
attempt=0
while IFS=$'\t' read -r region zone gpu mode; do
  attempt=$((attempt+1))
  echo "ATTEMPT $attempt $region $zone $gpu $mode $(date -u +%FT%TZ)"
  if [[ "$gpu" == nvidia-l4 ]]; then
    hardware=(--machine-type=g2-standard-4)
  else
    hardware=(--machine-type=n1-standard-4 --accelerator=type=nvidia-tesla-t4,count=1)
  fi
  if gcloud compute instances create "$vm" --project="$project" --zone="$zone" \
    "${hardware[@]}" --provisioning-model="$mode" \
    --image-project=deeplearning-platform-release --image="$image" \
    --boot-disk-type=pd-standard --boot-disk-size=100GB --no-service-account --no-scopes \
    --maintenance-policy=TERMINATE --no-restart-on-failure \
    --max-run-duration=2h --instance-termination-action=STOP \
    --no-address --labels=purpose=voc-20-question-pilot --quiet > "$result_dir/attempt-$attempt.log" 2>&1; then
    created=true
    echo "ALLOCATED $zone $gpu $mode"
    break
  fi
  tail -n 6 "$result_dir/attempt-$attempt.log"
  if gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format='value(status)' > "$result_dir/failed_status.txt" 2>/dev/null; then
    created=true
    echo 'Instance exists after unsuccessful creation; stop and inspect.' >&2
    exit 1
  fi
done < "$result_dir/candidates.tsv"
[[ "$created" == true ]] || { echo 'All candidate pools exhausted.' >&2; exit 1; }
printf '%s\n' "$zone" > "$result_dir/zone.txt"
gcloud services enable iap.googleapis.com --project="$project"
gcloud compute routers create "$router" --project="$project" --region="$region" --network=default --quiet
router_created=true
gcloud compute routers nats create voc-pilot-nat --router="$router" --project="$project" --region="$region" --nat-custom-subnet-ip-ranges=default --auto-allocate-nat-external-ips --quiet
gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result_dir/instance_before.json"
python3 - "$result_dir/instance_before.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); s=r['scheduling']
assert int(s['maxRunDuration']['seconds'])<=7200 and s['instanceTerminationAction']=='STOP', 'Runtime guard missing'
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
  --command='sudo mkdir -p /opt/voc-pilot && sudo tar -xzf ~/source.tar.gz -C /opt/voc-pilot && sudo bash /opt/voc-pilot/scripts/gcp_pilot_vm.sh' \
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
