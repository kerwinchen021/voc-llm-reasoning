"""Allocated-GPU compatibility check using training prefixes, before serving."""
from pathlib import Path
import argparse,json
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.dense_stop_design import ENCODER
from scripts.lora_value_controller import load_trained
from scripts.measure_tail_stage import exact_hidden_batch
from scripts.paired_repair_features import RepairFeatures
from scripts.semantic_features import prefix_hash
from voc_controller.state import State


def check(model,package,output):
    model,package,output=Path(model),Path(package),Path(output)
    items=json.loads((package/'new-training-items.json').read_text())[:8];states=[State.from_dict(r['state']) for r in items]
    old,_=load_trained(ENCODER);reference=exact_hidden_batch(old,states)
    extractor=RepairFeatures(model/'final');first,_=extractor.extract(states,'paired_repair');prior,_=extractor.extract(states,'previous');again,_=extractor.extract(states,'paired_repair')
    prior_delta=float(np.max(np.abs(reference-prior)));restoration_delta=float(np.max(np.abs(first-again)))
    require(prior_delta<=1e-5 and restoration_delta<=1e-5,'Shared-base adapter switching changed a frozen encoder')
    r=dict(status='passed',training_questions=8,prefix_sha256=[prefix_hash(s) for s in states],
        isolated_previous_vs_shared_max_abs_difference=prior_delta,new_adapter_switchback_max_abs_difference=restoration_delta,
        controller_feature_models=extractor.metadata,source_sha256=digest(__file__),test_outcomes_used=False,
        scope='Allocated-GPU equivalence on eight saved training prefixes, not a quality result or a full encoder audit on all future states. Temporary second backbone is only used in this check; serving uses one shared backbone.')
    output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r));return r


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('model','package','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();check(a.model,a.package,a.output)
