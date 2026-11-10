"""Reconcile provider cleanup stuck after a failed, never-started bulk insert.

Only this search's explicitly named temporary instances may be deleted. A
provider insert resource-availability error, STOPPING state and absent start
timestamp must all agree. Actual running/previously started VMs are untouched.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time

from scripts.global_gpu_search import Cloud,write
from scripts.audit_compare_study import require


def watch(config,pid):
    cloud=Cloud(config);root=Path(config['output']);prefix='voc-global-'+root.name[-13:].lower()+'-'
    output=root/'failed-ghost-cleanup';output.mkdir(exist_ok=True)
    while True:
        try:os.kill(pid,0)
        except ProcessLookupError:return
        fleet=cloud.read(['compute','instances','list'])
        if any(v['name'].startswith(prefix) and v.get('lastStartTimestamp') for v in fleet):
            print('Actual allocation observed; hand cleanup back to study supervisor.',flush=True);return
        for v in fleet:
            if not(v['name'].startswith(prefix) and v['status']=='STOPPING' and not v.get('lastStartTimestamp')):continue
            require(v.get('labels',{}).get('voc-study')=='global-20261110','Unexpected ownership label')
            ops=cloud.read(['compute','operations','list','--filter=targetLink:'+v['name']])
            inserts=[o for o in ops if o.get('operationType')=='insert']
            if len(inserts)!=1:continue
            errors=inserts[0].get('error',{}).get('errors',[])
            if not errors or any(e.get('code') not in ('ZONE_RESOURCE_POOL_EXHAUSTED','ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS') for e in errors):continue
            zone=v['zone'].split('/')[-1]
            # Re-read immediately before mutation, preserving both provider
            # records. Never infer a failed boot from an SDK exit code alone.
            current=cloud.read(['compute','instances','describe',v['name'],'--zone='+zone])
            require(current['status']=='STOPPING' and not current.get('lastStartTimestamp'),'Failed allocation state changed')
            folder=output/v['name'];folder.mkdir(exist_ok=False)
            write(folder/'before.json',current);write(folder/'insert-operations.json',inserts)
            p=cloud.command(['compute','instances','delete',v['name'],'--zone='+zone],folder/'delete')
            require(p.returncode==0,'Failed temporary allocation deletion did not complete')
            print('Deleted never-started resource-availability failure: '+v['name'],flush=True)
        time.sleep(20)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--supervisor-pid',required=True,type=int)
    a=p.parse_args();watch(json.loads(Path(a.config).read_text()),a.supervisor_pid)


if __name__=='__main__':main()
