"""Read public regional SKU prices with official CLI OAuth held only in memory.

Enable the free Cloud Billing API separately if needed. No API key, credential
export, billing-account change, VM operation or invoice claim is made here.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.parse
import urllib.request

from scripts.verify_resource_prices import CATALOG


def capture(gcloud,config_dir,project,destination,raw_directory=None,profile='t4-east4'):
    regions={'global-gpu':'global','t4-east4':'us-east4','t4-central1':'us-central1','t4-west1':'us-west1','l4-central1':'us-central1','l4-east1':'us-east1','l4-west1':'us-west1'}
    if profile not in regions:raise ValueError('Unregistered price profile')
    region=regions[profile]
    env=os.environ.copy();env.update(CLOUDSDK_CONFIG=str(Path(config_dir).resolve()),
        CLOUDSDK_CORE_DISABLE_USAGE_REPORTING='true',CLOUDSDK_COMPONENT_MANAGER_DISABLE_UPDATE_CHECK='true')
    bearer=subprocess.check_output([gcloud,'auth','print-access-token','--quiet'],env=env,text=True).strip()
    selected=[];pages=[];page=''
    if raw_directory:Path(raw_directory).mkdir(parents=True,exist_ok=False)
    for index in range(50):
        params={'currencyCode':'USD','pageSize':5000}
        if page:params['pageToken']=page
        request=urllib.request.Request(CATALOG+'?'+urllib.parse.urlencode(params),
            headers={'Authorization':'Bearer '+bearer,'x-goog-user-project':project})
        with urllib.request.urlopen(request,timeout=60) as response:raw=response.read()
        if raw_directory:(Path(raw_directory)/f'page-{index:02d}.json').write_bytes(raw)
        data=json.loads(raw);rows=data.get('skus',[])
        gpu_word,cpu_word=('t4','n1') if profile.startswith('t4') else ('l4','g2')
        if profile=='global-gpu':
            selected.extend(r for r in rows if any(w in r['description'].lower() for w in ('t4 gpu','l4 gpu','v100 gpu')) or
                (any(w in r['description'].lower() for w in ('n1 predefined instance','g2 instance')) and
                 any(w in r['description'].lower() for w in ('core','ram'))))
        else:selected.extend(r for r in rows if region in r.get('serviceRegions',[]) and
            (gpu_word in r['description'].lower() or (cpu_word in r['description'].lower() and
            any(s in r['description'].lower() for s in ('core','ram')))))
        pages.append({'page_index':index,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'skus':len(rows)})
        page=data.get('nextPageToken','')
        print(json.dumps({'catalog_page':index,'skus':len(rows),'selected_skus':len(selected)}),flush=True)
        if not page:break
    if page:raise ValueError('Catalog pagination limit exceeded; no partial price record published')
    report={'retrieved_at_utc':datetime.now(timezone.utc).isoformat(),'source_url':CATALOG,
        'currency':'USD','region':region,'pages':pages,'skus':selected,'complete':True}
    with Path(destination).open('x') as handle:handle.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('gcloud','config-dir','project','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--raw-directory');parser.add_argument('--profile',choices=('global-gpu','t4-east4','t4-central1','t4-west1','l4-central1','l4-east1','l4-west1'),default='t4-east4');args=parser.parse_args()
    capture(args.gcloud,args.config_dir,args.project,args.output,args.raw_directory,args.profile)


if __name__=='__main__':main()
