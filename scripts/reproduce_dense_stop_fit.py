"""Re-fit saved frozen features on CPU, without reading the test bank/results."""
from pathlib import Path
import argparse,json,tempfile,time
from scripts.audit_compare_study import digest,require
from scripts.audit_gain_study import max_numeric_difference
from scripts.dense_stop_design import ART,REGISTRY
from scripts.train_dense_stop import train


def reproduce(root,output,tolerance=1e-6):
    root,output=Path(root),Path(output)
    reg=json.loads(REGISTRY.read_text());registration=json.loads((ART/'REGISTRATION.json').read_text())
    for name,sha in registration['runtime_source_sha256'].items():
        require(digest(name)==sha,'Executed training implementation changed')
    for name,sha in reg['fitting_input_sha256'].items():require(digest(name)==sha,'Frozen old fitting input changed')
    package=root/'training';original=root/'model'
    before={p.name:digest(p) for p in package.iterdir() if p.is_file()}
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='dense-stop-refit-',dir='outputs') as d:
        fresh=Path(d)/'model';train(package,fresh,time.time()+2100)
        deltas={};identical=0;checked=0
        for path in sorted(fresh.rglob('*.json')):
            relative=path.relative_to(fresh);saved=json.loads((original/relative).read_text());new=json.loads(path.read_text())
            if str(relative)=='PRIMARY_LOCK.json':
                for obj in (saved,new):
                    obj.pop('wall_seconds');obj.pop('started_at_utc')
            if str(relative)=='resource-model.json':saved.pop('plan_calibration',None)
            delta=max_numeric_difference(saved,new);require(delta<=tolerance,'CPU refit changed '+str(relative))
            deltas[str(relative)]=delta;checked+=1;identical+=int(delta==0)
    require(before=={p.name:digest(p) for p in package.iterdir() if p.is_file()},'Fitting inputs were mutated')
    report=dict(status='passed',json_artifacts_compared=checked,exact_numeric_matches=identical,
        maximum_numeric_difference=max(deltas.values()),per_artifact_maximum_difference=deltas,
        tolerance=tolerance,training_inputs_unchanged=True,fresh_test_files_read=False,gpu_used=False,
        encoder_forward_rerun=False,resource_calibration_included=False,source_sha256=digest(__file__),
        fitting_manifest_sha256=digest(package/'manifest.json'),wall_seconds=time.perf_counter()-start,
        scope='Both final heads, all four question-fold heads per kind, OOF predictions, primary choice, mean gains and pre-calibration physical model are refitted from immutable saved training prefixes/features. Only run timestamps/duration are ignored. Encoder forward and on-policy calibration have separate checks.')
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();r=reproduce(a.root,a.output)
    print(json.dumps({k:r[k] for k in ('status','json_artifacts_compared','maximum_numeric_difference','wall_seconds')}))
