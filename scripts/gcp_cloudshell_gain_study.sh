#!/usr/bin/env bash
# Registered cumulative USD20 modes, or explicitly funded USD30 expanded mode.
set -euo pipefail
project=dark-autumn-514107-a2
vm=voc-pilot-search-001
zone=us-east4-a
region=us-east4
router=voc-pilot-router
mode=${VOC_GAIN_MODE:-study}
[[ "$mode" == study || "$mode" == extension || "$mode" == refinement || "$mode" == budget || "$mode" == budget_large || "$mode" == budget_supplement ]]
cloud_workspace=${VOC_CLOUD_WORKSPACE:-"$HOME/voc-pilot"}
cd "$cloud_workspace"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
if [[ "$mode" == budget_supplement ]]; then
  result_dir="$cloud_workspace/outputs/gcp-budget-supplement-$stamp"
  remote_workspace="/opt/voc-pilot/budget-supplement-$stamp"
  output_root=outputs/budget-supplement-001
elif [[ "$mode" == budget_large ]]; then
  result_dir="$cloud_workspace/outputs/gcp-budget-large-$stamp"
  remote_workspace="/opt/voc-pilot/budget-large-$stamp"
  output_root=outputs/budget-large-001
elif [[ "$mode" == budget ]]; then
  result_dir="$cloud_workspace/outputs/gcp-budget-$stamp"
  remote_workspace="/opt/voc-pilot/budget-sweep-$stamp"
  output_root=outputs/budget-sweep-001
elif [[ "$mode" == refinement ]]; then
  result_dir="$cloud_workspace/outputs/gcp-gain-refinement-$stamp"
  remote_workspace="/opt/voc-pilot/gain-refinement-$stamp"
  output_root=outputs/gain-refinement-001
elif [[ "$mode" == extension ]]; then
  result_dir="$cloud_workspace/outputs/gcp-gain-extension-$stamp"
  remote_workspace="/opt/voc-pilot/gain-extension-$stamp"
  output_root=outputs/gain-extension-001
else
  result_dir="$cloud_workspace/outputs/gcp-gain-$stamp"
  remote_workspace="/opt/voc-pilot/gain-study-$stamp"
  output_root=outputs/gain-study-001
fi
mkdir -p "$result_dir"
printf '%s\n' "$remote_workspace" > "$result_dir/remote_workspace.txt"
gcloud billing projects describe "$project" --format=json > "$result_dir/billing.json"
gcloud compute instances list --project="$project" --format=json > "$result_dir/instances_before.json"
gcloud compute routers list --project="$project" --format=json > "$result_dir/routers_before.json"
python3 - "$result_dir" "${VOC_GAIN_PREVIOUS_RESULT:-}" "$mode" <<'PY'
import json,sys
from datetime import datetime
import math
from pathlib import Path
p=Path(sys.argv[1]);b=json.load(open(p/'billing.json'))
assert b.get('billingEnabled') and b['billingAccountName']=='billingAccounts/01252D-6FE5F9-E06625'
rows=json.load(open(p/'instances_before.json'))
assert rows and all(r['name'] in ('voc-pilot-001','voc-pilot-search-001') and r['status']=='TERMINATED' for r in rows)
assert not json.load(open(p/'routers_before.json'))
t4=next(r for r in rows if r['name']=='voc-pilot-search-001')
actual=datetime.fromisoformat(t4['lastStartTimestamp'].replace('Z','+00:00'))
used=0
if sys.argv[2]:
 previous=Path(sys.argv[2]);before=json.load(open(previous/'instance_before.json'));after=json.load(open(previous/'instance_after.json'))
 start=datetime.fromisoformat(before['lastStartTimestamp'].replace('Z','+00:00'))
 stop=datetime.fromisoformat(after['lastStopTimestamp'].replace('Z','+00:00'))
 assert after['status']=='TERMINATED' and stop>=start and actual==start, 'Previous session timestamps do not match'
 earlier=json.load(open(previous/'budget_ledger.json')) if (previous/'budget_ledger.json').exists() else {}
 used=earlier.get('used_gpu_seconds_before_this_session',0)+math.ceil((stop-start).total_seconds())
else:
 assert actual==datetime.fromisoformat('2026-11-09T05:01:25.234+00:00'), 'Intervening run: audit cumulative budget first'
expanded=sys.argv[3] in ('budget_large','budget_supplement')
ceiling=61200 if expanded else 28800
maximum=ceiling-used-120
assert maximum>=3600, 'Insufficient cumulative runtime remains'
if sys.argv[3]=='budget_supplement':
 from scripts.budget_supplement import plan
 supplement=plan(sys.argv[2],maximum)
 json.dump(supplement,open(p/'budget_supplement_plan.json','w'),indent=2)
 if not supplement['run']:
  (p/'skip_gpu.txt').write_text('SUPPLEMENT_NOT_STARTED: '+supplement['reason']+'\n')
elif expanded:
 import tarfile,hashlib
 assert sys.argv[2], 'Expanded study needs the completed pilot allocation ledger'
 archive=Path(sys.argv[2])/'results.tar.gz'
 reference={'planning_seconds_per_question':375.,'basis':'Conservative fallback; no pilot scores read.'}
 with tarfile.open(archive) as saved:
  name='outputs/budget-sweep-001/evaluation/manifest.json'
  if name in saved.getnames():
   m=json.load(saved.extractfile(name))
   if m['status']=='complete' and m['counts']['states']>0:
    reference={'planning_seconds_per_question':1.25*m['wall_s']/m['counts']['states']+10,
               'pilot_questions':m['counts']['states'],'pilot_solo_wall_s':m['wall_s'],
               'basis':'Only completed pilot manifest counts and elapsed time; no answers/correctness read.'}
 reference['pilot_archive_sha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
 json.dump(reference,open(p/'pilot_runtime_reference.json','w'),indent=2)
if sys.argv[3]=='extension':
 assert sys.argv[2], 'Supplementary evaluation requires the completed primary run'
 from scripts.gain_extension import plan
 extension=plan(sys.argv[2],maximum,'artifacts/gain-study-20261109/PRE_UNBLINDING_SEAL.json')
 json.dump(extension,open(p/'extension_plan.json','w'),indent=2)
 print('SCORE_BLIND_EXTENSION_PLANNED questions='+str(extension['questions']),flush=True)
json.dump({'project_total_limit_usd':30 if expanded else 20,'current_round_planning_usd':20 if expanded else 10,
           'used_gpu_seconds_before_this_session':used,'this_session_max_seconds':maximum,
           'cumulative_current_round_seconds_ceiling':ceiling,'network_storage_reserve_usd':3 if expanded else 2,
           'note':'Includes failed compatibility and interrupted acquisition time; no reset.'},open(p/'budget_ledger.json','w'),indent=2)
(p/'remaining_seconds.txt').write_text(str(maximum)+' '+str(used)+'\n')
PY
read -r max_seconds prior_seconds < "$result_dir/remaining_seconds.txt"
if [[ -f "$result_dir/skip_gpu.txt" ]]; then
  cat "$result_dir/skip_gpu.txt"
  exit 0
fi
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
if [[ "$mode" == extension ]]; then
  sha256sum artifacts/gain-study-20261109/PRE_UNBLINDING_SEAL.json artifacts/gain-study-20261109/run/models/*.json >> "$result_dir/frozen_inputs.sha256"
fi
if [[ "$mode" == refinement ]]; then
  sha256sum configs/controller_refinement*.json examples/cohorts/refinement-20261109/{manifest.json,*.jsonl} scripts/train_crossfit_controller.py docs/CROSSFIT_REFINEMENT_PROTOCOL.md >> "$result_dir/frozen_inputs.sha256"
fi
if [[ "$mode" == budget ]]; then
  sha256sum configs/budget_sweep*.json examples/cohorts/budget-sweep-20261109/{manifest.json,*.jsonl} scripts/budget_gain.py scripts/budget_trial.py scripts/run_budget_sweep.py docs/BUDGET_SWEEP_PROTOCOL.md >> "$result_dir/frozen_inputs.sha256"
fi
if [[ "$mode" == budget_large ]]; then
  sha256sum configs/budget_large*.json examples/cohorts/budget-large-20261109/{manifest.json,*.jsonl} scripts/budget_gain.py scripts/budget_trial.py scripts/run_budget_large.py docs/BUDGET_LARGE_PROTOCOL.md >> "$result_dir/frozen_inputs.sha256"
fi
if [[ "$mode" == budget_supplement ]]; then
  sha256sum configs/budget_large*.json examples/cohorts/budget-large-20261109/{manifest.json,test200.jsonl} scripts/budget_supplement.py scripts/run_budget_supplement.py scripts/budget_gain.py scripts/budget_trial.py docs/BUDGET_SUPPLEMENT_PROTOCOL.md artifacts/budget-large-20261109/run/{controller.json,budget-blind.json,controller-selection.json,budget-blind-selection.json,frozen-evaluation-plan.json} artifacts/budget-large-20261109/run/training100/{manifest.json,states.jsonl,rollouts.jsonl} >> "$result_dir/frozen_inputs.sha256"
fi
tar --exclude='._*' --exclude='__pycache__' --exclude='*.pyc' -czf "$result_dir/source.tar.gz" SOURCE_COMMIT README.md pyproject.toml voc_baseline voc_controller configs examples tests scripts artifacts
gcloud compute routers create "$router" --project="$project" --region="$region" --network=default --quiet
router_created=true
gcloud compute routers nats create voc-pilot-nat --router="$router" --project="$project" --region="$region" --nat-custom-subnet-ip-ranges=default --auto-allocate-nat-external-ips --quiet
gcloud compute instances set-scheduling "$vm" --project="$project" --zone="$zone" --max-run-duration="${max_seconds}s" --instance-termination-action=STOP --provisioning-model=SPOT --maintenance-policy=TERMINATE --no-restart-on-failure --quiet
created=true
gcloud compute instances start "$vm" --project="$project" --zone="$zone" --quiet
gcloud compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > "$result_dir/instance_before.json"
deadline=$(python3 - "$result_dir/instance_before.json" "$max_seconds" <<'PY'
import json,sys
from datetime import datetime
r=json.load(open(sys.argv[1]));s=r['scheduling']
assert r['machineType'].endswith('/n1-standard-4') and s['provisioningModel']=='SPOT'
assert len(r['guestAccelerators'])==1 and r['guestAccelerators'][0]['acceleratorType'].endswith('/nvidia-tesla-t4')
assert int(s['maxRunDuration']['seconds'])<=int(sys.argv[2]) and s['instanceTerminationAction']=='STOP'
print(int(datetime.fromisoformat(r['lastStartTimestamp'].replace('Z','+00:00')).timestamp())+int(sys.argv[2])-600)
PY
)
for attempt in $(seq 1 20); do
  if gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet --command='true'; then break; fi
  sleep 10
done
gcloud compute scp "$result_dir/source.tar.gz" "$vm:~/gain-source.tar.gz" --project="$project" --zone="$zone" --tunnel-through-iap --quiet
extension_copy=''
if [[ "$mode" == extension ]]; then
  gcloud compute scp "$result_dir/extension_plan.json" "$vm:~/gain-extension-plan.json" --project="$project" --zone="$zone" --tunnel-through-iap --quiet
  extension_copy=" && sudo cp ~/gain-extension-plan.json '$remote_workspace/extension_plan.json'"
fi
if [[ "$mode" == budget_large ]]; then
  gcloud compute scp "$result_dir/pilot_runtime_reference.json" "$vm:~/budget-pilot-reference.json" --project="$project" --zone="$zone" --tunnel-through-iap --quiet
  extension_copy=" && sudo cp ~/budget-pilot-reference.json '$remote_workspace/pilot_runtime_reference.json'"
fi
if [[ "$mode" == budget_supplement ]]; then
  gcloud compute scp "$result_dir/budget_supplement_plan.json" "$vm:~/budget-supplement-plan.json" --project="$project" --zone="$zone" --tunnel-through-iap --quiet
  extension_copy=" && sudo cp ~/budget-supplement-plan.json '$remote_workspace/budget_supplement_plan.json'"
fi
set +e
gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet \
  --command="sudo mkdir '$remote_workspace' && sudo tar -xzf ~/gain-source.tar.gz -C '$remote_workspace'$extension_copy && sudo env VOC_STUDY_WORKSPACE='$remote_workspace' VOC_DEADLINE_EPOCH='$deadline' VOC_PRIOR_GPU_SECONDS='$prior_seconds' VOC_GAIN_MODE='$mode' bash '$remote_workspace/scripts/gcp_gain_vm.sh'" 2>&1 | tee "$result_dir/run.log"
run_code=${PIPESTATUS[0]}
set -e
gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet \
  --command="sudo tar -czf /tmp/voc-gain-results.tar.gz -C '$remote_workspace' '$output_root' && sudo chmod 644 /tmp/voc-gain-results.tar.gz"
gcloud compute scp "$vm:/tmp/voc-gain-results.tar.gz" "$result_dir/results.tar.gz" --project="$project" --zone="$zone" --tunnel-through-iap --quiet
printf '%s\n' "$run_code" > "$result_dir/ssh_exit_code.txt"
echo "GAIN_RESULTS_SAVED=$result_dir; stopping VM and removing temporary NAT."
exit "$run_code"
