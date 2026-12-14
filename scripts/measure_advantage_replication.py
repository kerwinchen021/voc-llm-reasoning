"""Explicit registry binding for the unchanged frozen22-policy measurement engine."""
import argparse,json
from datetime import datetime,timezone
from pathlib import Path
from scripts import measure_advantage_voc as engine
from scripts.advantage_replication_design import REGISTRY
from scripts.audit_compare_study import digest,require

def evaluate(config,output,model):
 registry=json.loads(REGISTRY.read_text())
 for path,sha in registry['inference_helper_sha256'].items():require(digest(path)==sha,'Frozen inference helper changed')
 for name,sha in registry['model_sha256'].items():require(digest(Path(model)/name)==sha,'Frozen model changed')
 proof=dict(bound_at_utc=datetime.now(timezone.utc).isoformat(),entrypoint_source_sha256=digest(__file__),
  engine_source_sha256=digest('scripts/measure_advantage_voc.py'),registry_sha256=digest(REGISTRY),
  model_sha256=registry['model_sha256'],source_commit=Path('SOURCE_COMMIT').read_text().strip(),parameters_changed=False,training_performed=False)
 (Path(output).parent/'REPLICATION_ENTRYPOINT.json').write_text(json.dumps(proof,indent=2)+'\n')
 # The engine's process-local registry is a configuration dependency. Its
 # selection function, models, scheduling, seeds and grading are unchanged.
 original=engine.REGISTRY;engine.REGISTRY=REGISTRY
 try:return engine.evaluate(config,output,model,'test')
 finally:engine.REGISTRY=original

if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('config','output','model'):p.add_argument('--'+k,required=True)
 a=p.parse_args();evaluate(a.config,a.output,a.model)
