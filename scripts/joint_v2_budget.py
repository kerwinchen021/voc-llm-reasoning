"""Carry the closed ledger into the explicitly authorized USD55 round."""
from __future__ import annotations
from datetime import datetime,timezone
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tarfile
from scripts.audit_compare_study import digest,require

ART=Path('artifacts/joint-voc-20261111')


def prior_accounting():
    authorization=json.loads((ART/'AUTHORIZATION.json').read_text())
    closed=Path('artifacts/global-gpu-study-20261110/FINAL_ALLOCATION.json')
    require(digest(closed)==authorization['previous_final_allocation_sha256'] and
        authorization['project_total_limit_usd']==55 and authorization['allowance_reset'] is False,'Unlinked authorization or ledger reset')
    row=json.loads(closed.read_text());account=row['accounting'];records=row['provider_records']
    b=records['before'];a=records['after'];seconds=math.ceil((datetime.fromisoformat(a['lastStopTimestamp'])-datetime.fromisoformat(b['lastStartTimestamp'])).total_seconds())
    require(a['status']=='TERMINATED' and seconds==account['new_rounded_allocated_seconds'] and
        abs(seconds*account['hourly_guard_usd']/3600-account['new_guard_charge_usd'])<1e-9 and
        abs(account['prior_planning_usd']+account['new_guard_charge_usd']-account['current_planning_usd'])<1e-9,
        'Closed provider duration/expense changed')
    require(account['current_planning_usd']==authorization['previous_cumulative_conservative_planning_usd']==41.660252621349656,'Historical planning amount changed')
    reserve=.25
    return {'previous_conservative_project_planning_usd':account['current_planning_usd'],
        'additional_new_image_disk_network_reserve_usd':reserve,'current_planning_usd':account['current_planning_usd']+reserve,
        'previous_final_allocation_sha256':digest(closed),'authorization_sha256':digest(ART/'AUTHORIZATION.json'),
        'historical_reserves_retained':True,'allowance_reset':False,'invoice_claim':False}


def runtime_guard(prior_planning_usd,hourly_guard):
    require(math.isfinite(prior_planning_usd) and 41.660252621349656<=prior_planning_usd<55 and
        math.isfinite(hourly_guard) and hourly_guard>=1.,'Invalid cumulative guard')
    seconds=min(36000,math.floor((55-prior_planning_usd-.25)*3600/hourly_guard))
    require(seconds>=14400,'Insufficient protected allowance for another allocation')
    return {'project_total_limit_usd':55,'prior_conservative_planning_usd':prior_planning_usd,
        'conservative_hourly_guard_usd':hourly_guard,'provider_running_seconds_limit':seconds,
        'shutdown_reserve_usd':.25,'worst_project_planning_usd':prior_planning_usd+seconds*hourly_guard/3600,
        'allowance_reset':False}


def build(archive,manifest):
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/panfeng-jiang'],text=True).split()[0]
    require(head==remote,'Push source before paid execution')
    paths=['pyproject.toml','voc_controller','voc_baseline','scripts','configs','examples/cohorts',
        'artifacts/budget-large-20261109/run/controller.json','artifacts/global-gpu-study-20261110/run/model/controller.json',
        str(ART)]
    raw=subprocess.check_output(['git','archive','--format=tar',head,*paths]);hashes={}
    with tarfile.open(fileobj=io.BytesIO(raw)) as incoming,tarfile.open(archive,'w:gz') as out:
        for member in incoming:
            if member.isdir():out.addfile(member);continue
            require(member.isfile(),'Unexpected source member')
            data=incoming.extractfile(member).read();hashes[member.name]=hashlib.sha256(data).hexdigest();out.addfile(member,io.BytesIO(data))
        data=(head+'\n').encode();m=tarfile.TarInfo('SOURCE_COMMIT');m.size=len(data);out.addfile(m,io.BytesIO(data))
    result={'source_commit':head,'archive_sha256':digest(archive),'archive_bytes':Path(archive).stat().st_size,
        'file_sha256':hashes,'built_at_utc':datetime.now(timezone.utc).isoformat()}
    Path(manifest).write_text(json.dumps(result,indent=2)+'\n');return result
