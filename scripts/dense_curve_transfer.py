"""Freeze the old fixed-budget response curve before viewing new-cohort labels.

This is a post-launch, pre-unblinding descriptive prediction check. It does not
change the registered controller, test size, controls or efficiency analyses.
"""
from pathlib import Path
import argparse,csv,json,subprocess
import numpy as np
from scipy.special import expit,logit
from scripts.audit_compare_study import digest,require
from scripts.analyze_joint_v2 import design
from scripts.global_gpu_search import utcnow

ART=Path('artifacts/dense-curve-transfer-20261113')
FIRST=Path('artifacts/dense-stop-20261113')
CONFIRM=Path('artifacts/frozen-dense-confirm-20261113')


def register():
    require(not ART.exists(),'Never replace a curve prediction registration')
    require(not (CONFIRM/'IMPORT_FULL.json').exists(),'Freeze the prediction check before unblinding')
    a=json.loads((FIRST/'analysis/ANALYSIS.json').read_text());fit=json.loads((FIRST/'curve-fits/CURVE_FITS.json').read_text())['curves']['Fixed budgets']
    rows=[r for r in a['points'] if r['configuration_id'] in a['groups']['Fixed budgets']]
    require(len(rows)==9 and a['questions']==64 and json.loads((FIRST/'AUDIT.json').read_text())['status']=='passed','Require old complete fixed-budget observations')
    tokens=np.array([r['full_generated_tokens'] for r in rows]);accuracy=np.array([r['accuracy'] for r in rows]);n=64
    x,center,scale=design(tokens);ridge=fit['selected']['ridge'];target=logit((n*accuracy+.5)/(n+1))
    coef=np.linalg.solve(x.T@x+np.diag([0.,ridge,ridge]),x.T@target)
    model=dict(schema='frozen_fixed_budget_curve_v1',coefficients=coef.tolist(),log_token_center=center,log_token_scale=scale,
        ridge=ridge,training_questions=64,training_configurations=9,min_tokens=float(tokens.min()),max_tokens=float(tokens.max()),
        constant_prediction=float(accuracy.mean()),old_fixed_budget_points=rows,
        selection='Reuse the already reported old-cohort leave-configuration-out ridge choice; no new-cohort fit or calibration.')
    ART.mkdir();(ART/'FROZEN_MODEL.json').write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
    inputs=[FIRST/'AUDIT.json',FIRST/'analysis/ANALYSIS.json',FIRST/'curve-fits/CURVE_FITS.json',Path(__file__).relative_to(Path.cwd())]
    registration=dict(registered_at_utc=utcnow(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_sha256=digest(__file__),frozen_model_sha256=digest(ART/'FROZEN_MODEL.json'),input_sha256={str(p):digest(p) for p in inputs},
        target_bank='frozen-dense-confirm-20261113',target_results_inspected=False,formal_controller_unchanged=True,
        planned_metrics=['RMSE percentage points on old token support','MAE percentage points on old token support','constant predictor RMSE on identical supported cells','supported configuration fraction'],
        curve_form='sigmoid quadratic in standardized log full generated tokens; old same-bank smoothing only',
        target_fit_or_calibration=False,unsupported_extrapolation=False,efficiency_primary_changed=False,
        scope='Post-launch, pre-unblinding analysis plan for a descriptive prediction challenge. Old64 is exploratory; target questions remain separate. Nine target configurations share questions and are not nine IID experiments. Failure is retained; no universal or cross-model law claim.')
    (ART/'REGISTRATION.json').write_text(json.dumps(registration,indent=2)+'\n');return registration


def predict(model,tokens):
    t=np.asarray(tokens,float);require((t>0).all() and np.isfinite(t).all(),'Invalid measured tokens')
    z=(np.log(t)-model['log_token_center'])/model['log_token_scale']
    return expit(np.c_[np.ones(len(t)),z,z*z]@np.asarray(model['coefficients']))


def evaluate():
    require(not (ART/'TRANSFER.json').exists(),'Never overwrite a completed transfer evaluation')
    reg=json.loads((ART/'REGISTRATION.json').read_text());model=json.loads((ART/'FROZEN_MODEL.json').read_text())
    require(digest(__file__)==reg['source_sha256'] and digest(ART/'FROZEN_MODEL.json')==reg['frozen_model_sha256'],'Frozen prediction procedure changed')
    for p,h in reg['input_sha256'].items():require(digest(p)==h,'Old evidence changed')
    seal=json.loads((CONFIRM/'IMPORT_FULL.json').read_text())['choice_seal_commit']
    for path in (ART/'REGISTRATION.json',ART/'FROZEN_MODEL.json'):
        require(subprocess.check_output(['git','show',seal+':'+str(path)])==path.read_bytes(),'Curve was not pushed before target unblinding')
    a=json.loads((CONFIRM/'analysis/ANALYSIS.json').read_text());require(a['status']=='complete'
        and json.loads((CONFIRM/'AUDIT.json').read_text())['status']=='passed','Require independent audited observations')
    rows=[];old_ids={r['configuration_id'] for r in model['old_fixed_budget_points']}
    cells=[r for r in a['points'] if r['configuration_id'] in a['groups']['Fixed budgets']]
    require(len(cells)==9 and {r['configuration_id'] for r in cells}==old_ids,'Keep all common fixed configurations')
    for r in cells:
        t=r['full_generated_tokens'];supported=model['min_tokens']<=t<=model['max_tokens'];p=float(predict(model,[t])[0]) if supported else None
        rows.append(dict(configuration_id=r['configuration_id'],full_generated_tokens=t,accuracy=r['accuracy'],inside_old_token_support=supported,
            frozen_curve_prediction=p,old_constant_prediction=model['constant_prediction'] if supported else None,
            curve_residual_pp=None if p is None else 100*(p-r['accuracy']),
            constant_residual_pp=None if p is None else 100*(model['constant_prediction']-r['accuracy'])))
    supported=[r for r in rows if r['inside_old_token_support']]
    def error(key,kind):
        e=np.array([r[key] for r in supported]);return None if not len(e) else float(np.sqrt(np.mean(e*e)) if kind=='rmse' else np.mean(abs(e)))
    result=dict(status='complete',source_sha256=digest(__file__),registration_sha256=digest(ART/'REGISTRATION.json'),
        frozen_model_sha256=digest(ART/'FROZEN_MODEL.json'),target_analysis_sha256=digest(CONFIRM/'analysis/ANALYSIS.json'),
        source_questions=64,target_questions=a['questions'],source_configurations=9,target_configurations=9,
        supported_configurations=len(supported),coverage_fraction=len(supported)/9,rows=rows,
        curve_rmse_pp=error('curve_residual_pp','rmse'),curve_mae_pp=error('curve_residual_pp','mae'),
        constant_rmse_pp=error('constant_residual_pp','rmse'),constant_mae_pp=error('constant_residual_pp','mae'),
        unsupported_extrapolation=False,new_observations_added=False,target_fit_or_calibration=False,cohorts_pooled=False,
        scope=reg['scope']+' Unsupported settings remain as observed rows with no prediction; they are not dropped from the main19-configuration study. Aggregate-configuration RMSE is descriptive, with no IID inference or significance claim.')
    (ART/'TRANSFER.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (ART/'transfer.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');a=p.parse_args()
    r=register() if a.register else evaluate();print(json.dumps({k:v for k,v in r.items() if k not in ('input_sha256','rows')}))
