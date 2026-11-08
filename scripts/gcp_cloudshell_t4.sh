#!/usr/bin/env bash
# Invoke inside Google Cloud Shell after extracting the uploaded source archive.
# Dedicated 20-question pilot; never changes existing instances or other projects.
set -euo pipefail
project=dark-autumn-514107-a2
vm=voc-pilot-t4-001
zone=us-central1-a
# Override only with supported zones in the selected region.
region=${VOC_REGION:-us-central1}
case "$region" in
  us-central1) zones=(us-central1-a us-central1-c us-central1-f us-central1-b);;
  us-east1) zones=(us-east1-b us-east1-c us-east1-d);;
  us-west1) zones=(us-west1-a us-west1-b us-west1-c);;
  *) echo "Region not budget-reviewed" >&2; exit 1;;
esac
gpu=${VOC_GPU:-t4}
case "$gpu" in
  t4) hardware=(--machine-type=n1-standard-4 --accelerator=type=nvidia-tesla-t4,count=1);;
  l4) hardware=(--machine-type=g2-standard-4);;
  *) echo "GPU not budget-reviewed" >&2; exit 1;;
esac
image=pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261029
source_root="$HOME/voc-pilot"
cd "$source_root"
result_dir="$source_root/outputs/gcp-pilot-t4-$(date -u +%Y%m%dT%H%M%SZ)"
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
gcloud services enable iap.googleapis.com --project="$project"
gcloud compute routers create "$router" --project="$project" --region="$region" --network=default --quiet
router_created=true
gcloud compute routers nats create voc-pilot-nat --router="$router" --project="$project" --region="$region" --nat-custom-subnet-ip-ranges=default --auto-allocate-nat-external-ips --quiet
# Sequential attempts never run more than one GPU; support does not imply stock.
for zone in "${zones[@]}"; do
  if gcloud compute instances create "$vm" --project="$project" --zone="$zone" \
    "${hardware[@]}" \
    --image-project=deeplearning-platform-release --image="$image" \
    --boot-disk-type=pd-standard --boot-disk-size=100GB --no-service-account --no-scopes \
    --maintenance-policy=TERMINATE --no-restart-on-failure \
    --max-run-duration=2h --instance-termination-action=STOP \
    --no-address --labels=purpose=voc-20-question-pilot --quiet; then
    created=true
    break
  fi
  # A failed request must not leave a running instance before another attempt.
  if gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format='value(status)' > "$result_dir/failed_status.txt" 2>/dev/null; then
    echo 'Instance exists after unsuccessful creation; stop and inspect.' >&2
    created=true
    exit 1
  fi
done
[[ "$created" == true ]] || { echo 'No selected GPU capacity found.' >&2; exit 1; }
printf '%s\n' "$zone" > "$result_dir/zone.txt"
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
