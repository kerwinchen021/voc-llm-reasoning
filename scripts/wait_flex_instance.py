"""Observe one bounded queued request; write RUNNING proof only after allocation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import time


def wait(read,save,timeout,now=time.monotonic,sleep=time.sleep):
    started=now();observations=[]
    while now()-started<timeout:
        raw=read();row=json.loads(raw);status=row['status']
        observations.append({'status':status,'elapsed_seconds':now()-started})
        if status=='RUNNING':
            if not row.get('lastStartTimestamp'):raise ValueError('Running instance has no start timestamp')
            save(raw);return observations
        if status not in ('PENDING','PROVISIONING','STAGING','REPAIRING'):
            raise RuntimeError('Queued request ended before RUNNING: '+status)
        print(json.dumps({'phase':'waiting_for_capacity',**observations[-1]}),flush=True)
        sleep(min(15,max(0,timeout-(now()-started))))
    raise TimeoutError('Protected allocation wait expired; parent must cancel pending request')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('project','vm','zone','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--seconds',type=int,default=1020);args=parser.parse_args()
    def read():
        raw=subprocess.check_output(['gcloud','compute','instances','describe',args.vm,
            '--project='+args.project,'--zone='+args.zone,'--format=json','--quiet'])
        Path(args.output).with_name('queue_snapshot_last.json').write_bytes(raw)
        return raw
    observations=wait(read,lambda raw:Path(args.output).write_bytes(raw),args.seconds)
    Path(args.output).with_name('queue_observations.json').write_text(json.dumps(observations,indent=2)+'\n')


if __name__=='__main__':main()
