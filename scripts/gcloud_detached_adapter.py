#!/usr/bin/env python3
"""Local CLI transport adapter for unchanged frozen guest study scripts.

Ordinary gcloud operations pass through. Long guest study commands execute once
as a transient systemd service with a VM-local log and atomic exit record.
Polling connections may disappear without closing the inference stdout pipe.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


def command_argument(args):
    for index,value in enumerate(args):
        if value.startswith('--command='):return index,value.split('=',1)[1]
        if value=='--command' and index+1<len(args):return index,args[index+1]
    return None,None


def replacement(args,command):
    result=list(args);index,value=command_argument(result)
    if value is None:raise ValueError('Missing SSH command')
    if result[index]=='--command':result[index:index+2]=['--command='+command]
    else:result[index]='--command='+command
    return result


def detached_spec(command,now):
    match=re.search(r"VOC_DEADLINE_EPOCH='?(\d+)'?",command)
    if not match:raise ValueError('Long guest command needs its registered deadline')
    deadline=int(match[1]);remaining=int(deadline-now)
    if remaining<300:raise ValueError('Insufficient protected time for detached guest')
    identifier=hashlib.sha256(command.encode()).hexdigest()[:16]
    prefix='/var/tmp/voc-detached-'+identifier
    unit='voc-detached-'+identifier
    body='''#!/usr/bin/env bash
set +e
(
'''+command+'''
) > '''+shlex.quote(prefix+'.log')+''' 2>&1
code=$?
python3 - "$code" <<'PY'
from pathlib import Path
import json,sys
p=Path('''+repr(prefix+'.exit.json')+''')
t=p.with_suffix('.temporary')
t.write_text(json.dumps({'exit_code':int(sys.argv[1])}))
t.replace(p)
PY
exit "$code"
'''
    return {'unit':unit,'prefix':prefix,'deadline':deadline,'remaining':remaining,'body':body,
            'command_sha256':hashlib.sha256(command.encode()).hexdigest()}


def prepare_python(spec):
    prefix=spec['prefix'];unit=spec['unit']
    payload=base64.b64encode(spec['body'].encode()).decode()
    template="""from pathlib import Path
import base64,subprocess,os,pwd
ssh_user=os.environ.get('SUDO_USER') or pwd.getpwuid(os.getuid()).pw_name
ssh_home=pwd.getpwnam(ssh_user).pw_dir
p=Path(SCRIPT)
payload=base64.b64decode(PAYLOAD)
prior=p.exists()
if prior:
 assert p.read_bytes()==payload, 'Existing detached job differs'
else:p.write_bytes(payload)
finished=Path(EXIT_PATH).exists()
existing=subprocess.run(['systemctl','show',UNIT,'--property=LoadState','--value'],capture_output=True,text=True)
if not finished and existing.stdout.strip()=='not-found':
 assert not prior, 'Existing job lost its unit without an exit record; refuse automatic replay'
 subprocess.run(['systemd-run','--unit='+UNIT,'--property=RuntimeMaxSec='+RUNTIME,
  '--property=User='+ssh_user,'--property=WorkingDirectory='+ssh_home,'/bin/bash',str(p)],check=True)
print('DETACHED_GUEST_ACCEPTED '+UNIT)
"""
    replacements={'SCRIPT':repr(prefix+'.sh'),'PAYLOAD':repr(payload),'UNIT':repr(unit),
                  'RUNTIME':repr(str(spec['remaining'])),'EXIT_PATH':repr(prefix+'.exit.json')}
    # Substitute once in the template, never recursively inside encoded data.
    return re.sub(r'\b(SCRIPT|PAYLOAD|UNIT|RUNTIME|EXIT_PATH)\b',lambda m:replacements[m[0]],template)


def is_detached_study(command):
    return command is not None and any(s in command for s in (
        'scripts/gcp_gain_vm.sh','scripts/gcp_resource_vm.sh','scripts/gcp_batch_vm.sh','scripts/gcp_resume_batch_vm.sh','scripts/gcp_joint_v2_vm.sh','scripts/gcp_lora_vm.sh','scripts/gcp_tail_stage_vm.sh','scripts/gcp_restart_risk_vm.sh','scripts/gcp_advantage_vm.sh','scripts/gcp_advantage_replication_vm.sh'))


def main():
    real=os.environ['VOC_REAL_GCLOUD'];args=list(sys.argv[1:]);key=os.environ.get('VOC_TASK_COMPUTE_KEY')
    is_ssh=args[:2]==['compute','ssh'];is_scp=args[:2]==['compute','scp']
    if key and (is_ssh or is_scp) and not any(a.startswith('--ssh-key-file') for a in args):
        args.append('--ssh-key-file='+key)
    index,command=command_argument(args) if is_ssh else (None,None)
    long=is_detached_study(command)
    if not long:raise SystemExit(subprocess.run([real,*args]).returncode)
    spec=detached_spec(command,time.time());prefix=spec['prefix'];unit=spec['unit']
    prepare=prepare_python(spec)
    start=subprocess.run([real,*replacement(args,'sudo python3 -c '+shlex.quote(prepare))],capture_output=True,text=True)
    if start.returncode:
        sys.stderr.write(start.stderr);raise SystemExit(start.returncode)
    print('DETACHED_GUEST_ACCEPTED unit='+unit+' command_sha256='+spec['command_sha256'],flush=True)
    offset=0;failures=0
    while time.time()<spec['deadline']+30:
        poll="""from pathlib import Path
import json,base64,subprocess
p=Path(PREFIX+'.log');raw=p.read_bytes() if p.exists() else b''
exit_path=Path(PREFIX+'.exit.json')
state=subprocess.run(['systemctl','show',UNIT,'--property=ActiveState','--value'],capture_output=True,text=True).stdout.strip()
print(json.dumps({'data':base64.b64encode(raw[OFFSET:]).decode(),'size':len(raw),
 'exit':json.loads(exit_path.read_text())['exit_code'] if exit_path.exists() else None,'state':state}))
""".replace('PREFIX',repr(prefix)).replace('UNIT',repr(unit)).replace('OFFSET',str(offset))
        result=subprocess.run([real,*replacement(args,'sudo python3 -c '+shlex.quote(poll))],capture_output=True,text=True)
        try:
            if result.returncode:raise ValueError('Polling SSH failed')
            report=json.loads(result.stdout)
        except (ValueError,json.JSONDecodeError):
            failures+=1
            print('DETACHED_POLL_RETRY count='+str(failures),flush=True);time.sleep(10);continue
        chunk=base64.b64decode(report['data']);sys.stdout.buffer.write(chunk);sys.stdout.buffer.flush();offset=report['size']
        if report['exit'] is not None:raise SystemExit(report['exit'])
        if report['state'] in ('failed','inactive'):
            print('Detached guest ended without an exit record; preserve outputs.',file=sys.stderr);raise SystemExit(125)
        time.sleep(20)
    print('Detached guest deadline reached; provider/guest guard remains active.',file=sys.stderr)
    raise SystemExit(124)


if __name__=='__main__':main()
