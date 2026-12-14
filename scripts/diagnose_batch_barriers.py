"""Describe saved controller, engine and host waiting times without rerunning E."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np

from scripts.audit_compare_study import digest


def main():
    root=Path('artifacts/resource-study-20261110');receipt=json.loads((root/'CHOICES_RECEIPT.json').read_text())
    grouped=defaultdict(list);hashes={}
    for run in receipt['runs']:
        p=Path(run)/'batches.jsonl';hashes[str(p)]=digest(p)
        for line in p.read_text().splitlines():
            batch=json.loads(line);name=batch['configuration_id']
            if not name.startswith('Qwen/Qwen3-0.6B::') or not name.endswith('batch_8'):continue
            for q in batch['queries']:
                cost=q['action_record']['cost']
                grouped[(name,q['decision']['budget'])].append([q['decision']['controller_s'],
                    q['state']['prefix_wall_s'],cost['solver_s'],cost['inference_s'],q['latency_seconds']])
    rows=[]
    for (name,budget),values in sorted(grouped.items()):
        a=np.asarray(values);rows.append({'configuration_id':name,'chosen_budget':budget,'queries':len(a),
            'mean_controller_prefix_solver_engine_latency':a.mean(0).tolist(),
            'mean_host_solver_minus_engine_seconds':float((a[:,2]-a[:,3]).mean())})
    output=Path('artifacts/batch-voc-20261110/LEGACY_DIAGNOSTICS.json');output.parent.mkdir(exist_ok=True)
    with output.open('x') as handle:handle.write(json.dumps({'source_raw_sha256':hashes,'source_sha256':digest(__file__),
        'rows':rows,'scope':'Descriptive host waiting diagnosis, not a causal intervention or proof of every cost difference.'},indent=2)+'\n')
    print(json.dumps({'saved_batch8_diagnostic_rows':len(rows),'GPU_used':False}))


if __name__=='__main__':main()
