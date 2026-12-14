#!/usr/bin/env bash
# CPU-only prefix replay beside an unchanged B or C actor; no LLM calls.
set -euo pipefail
voc_actor_root=${1:?Missing frozen actor workspace}
voc_output_root=${2:?Missing registered output root}
case "$voc_output_root" in
  outputs/budget-large-001|outputs/budget-supplement-001) ;;
  *) exit 2 ;;
esac
voc_replay_directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$voc_actor_root/$voc_output_root/frozen-evaluation-plan.json" ]]
cd "$voc_actor_root"
exec sudo env PYTHONPATH="$voc_actor_root" /opt/voc-pilot/.venv-vllm0112/bin/python \
  "$voc_replay_directory/profile_source.py" \
  --states "$voc_actor_root/$voc_output_root/evaluation/states.jsonl" \
  --parent-plan "$voc_actor_root/$voc_output_root/frozen-evaluation-plan.json" \
  --aware "$voc_replay_directory/controller.json" \
  --blind "$voc_replay_directory/budget-blind.json" \
  --output "$voc_actor_root/$voc_output_root/secondary-full-budget"
