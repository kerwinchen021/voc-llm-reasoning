"""Reconstruct untempered next-token head features from cached frozen states.

No generation, gold answer or model fitting is involved. The public pinned
BF16 embedding tensor is converted to the existing float16 inference weights;
projection and softmax statistics use float32/float64 on CPU. These are features
of the frozen feature model, not calibrated answer-correctness probabilities.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import struct
import urllib.request
import numpy as np
from scripts.audit_compare_study import digest,require
from voc_controller.state import State

REVISION='c1899de289a04d12100db370d81485cdf75e47ca'
BASE='https://huggingface.co/Qwen/Qwen3-0.6B/resolve/'+REVISION+'/'
FIELDS=('next_entropy_normalized','next_top1_probability','next_top1_top2_margin',
    'next_renyi2_normalized','next_think_end_probability','next_eos_probability',
    'next_repeat_probability','next_think_end_at_maximum')


def byte_range(url,start,end):
    request=urllib.request.Request(url+f'?head-range={start}-{end}',headers={'Range':f'bytes={start}-{end}'})
    response=urllib.request.urlopen(request,timeout=60)
    if response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
        response.close();raise ValueError('Server did not honor bounded tensor range; no full-model download')
    return response


def download(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    for name in ('config.json','tokenizer_config.json'):
        if not (directory/name).exists():
            with urllib.request.urlopen(BASE+name,timeout=60) as r:(directory/name).write_bytes(r.read())
    config=json.loads((directory/'config.json').read_text());require(config['tie_word_embeddings'] is True,'Need explicitly tied frozen output head')
    url=BASE+'model.safetensors'
    with byte_range(url,0,7) as r:size=struct.unpack('<Q',r.read(8))[0]
    require(size<10_000_000,'Unexpected tensor header size')
    with byte_range(url,8,7+size) as r:raw=r.read(size+1)
    require(len(raw)==size,'Incomplete tensor header');header=json.loads(raw)
    tensor=header['model.embed_tokens.weight'];require(tensor['dtype']=='BF16' and tensor['shape']==[151936,1024],'Unexpected frozen head')
    a,b=tensor['data_offsets'];require(b-a==151936*1024*2 and b-a<400_000_000,'Unexpected bounded tensor bytes')
    path=directory/'tied_embedding.bf16.bin'
    if not path.exists():
        partial=path.with_suffix('.partial');count=0
        with byte_range(url,8+size+a,8+size+b-1) as r,partial.open('xb') as out:
            while True:
                chunk=r.read(1024*1024)
                if not chunk:break
                count+=len(chunk);require(count<=b-a,'Tensor range grew');out.write(chunk)
        require(count==b-a,'Incomplete tensor range');partial.replace(path)
    require(path.stat().st_size==b-a,'Cached tensor has wrong size')
    tokenizer=json.loads((directory/'tokenizer_config.json').read_text())
    ids={v['content']:int(k) for k,v in tokenizer['added_tokens_decoder'].items()}
    metadata={'model_id':'Qwen/Qwen3-0.6B','revision':REVISION,'source_url':url,'dtype':'BF16',
        'inference_weight_conversion':'BF16 to float16 to float32','shape':tensor['shape'],
        'tensor_name':'model.embed_tokens.weight','tie_word_embeddings':True,'tensor_sha256':digest(path),
        'config_sha256':digest(directory/'config.json'),'tokenizer_config_sha256':digest(directory/'tokenizer_config.json'),
        'think_end_id':ids['</think>'],'eos_id':config['eos_token_id'],'features':list(FIELDS),
        'no_full_model_download':True,'source_sha256':digest(__file__)}
    (directory/'HEAD_METADATA.json').write_text(json.dumps(metadata,indent=2)+'\n');return metadata


def weights_block(matrix,start,end,dtype):
    raw=np.asarray(matrix[start:end])
    if dtype=='BF16':raw=(raw.astype(np.uint32)<<16).view(np.float32)
    return raw.astype(np.float16).astype(np.float32)


def project(vectors,matrix,think_id,eos_id,last_ids,*,dtype='BF16',chunk_rows=4096):
    vectors=np.asarray(vectors,np.float32);n=len(vectors);vocab,width=matrix.shape
    last_ids=np.asarray(last_ids,int)
    require(vectors.shape==(n,width) and n>0 and np.isfinite(vectors).all() and last_ids.shape==(n,), 'Invalid causal state vectors')
    require(0<=think_id<vocab and 0<=eos_id<vocab and ((last_ids>=0)&(last_ids<vocab)).all(),'Token IDs outside frozen vocabulary')
    maximum=np.full(n,-np.inf);normalizer=np.zeros(n);weighted=np.zeros(n);squared=np.zeros(n)
    top=np.full((n,2),-np.inf);think=np.zeros(n);eos=np.zeros(n);repeat=np.zeros(n)
    for start in range(0,vocab,chunk_rows):
        end=min(vocab,start+chunk_rows);z=vectors@weights_block(matrix,start,end,dtype).T
        local=z.max(axis=1);new=np.maximum(maximum,local);scale=np.exp(maximum-new)
        e=np.exp(z.astype(float)-new[:,None]);normalizer=normalizer*scale+e.sum(axis=1)
        weighted=weighted*scale+(e*z).sum(axis=1);squared=squared*scale*scale+(e*e).sum(axis=1);maximum=new
        two=np.sort(z,axis=1)[:,-2:] if z.shape[1]>=2 else np.c_[np.full(n,-np.inf),z[:,0]]
        top=np.sort(np.c_[top,two],axis=1)[:,-2:]
        if start<=think_id<end:think=z[:,think_id-start].astype(float)
        if start<=eos_id<end:eos=z[:,eos_id-start].astype(float)
        mask=(last_ids>=start)&(last_ids<end);repeat[mask]=z[np.flatnonzero(mask),last_ids[mask]-start]
    logz=maximum+np.log(normalizer);entropy=np.clip((logz-weighted/normalizer)/np.log(vocab),0,1)
    renyi=np.clip(-np.log(squared/(normalizer*normalizer))/np.log(vocab),0,1)
    result=np.c_[entropy,1/normalizer,top[:,1]-top[:,0],renyi,
        np.exp(think-logz),np.exp(eos-logz),np.exp(repeat-logz),(think==maximum).astype(float)].astype(np.float32)
    require(np.isfinite(result).all(),'Nonfinite frozen-head feature');return result


def augment(vectors_path,items_path,directory,output):
    directory=Path(directory);metadata=json.loads((directory/'HEAD_METADATA.json').read_text())
    weights=directory/'tied_embedding.bf16.bin';require(digest(weights)==metadata['tensor_sha256'],'Frozen tensor changed')
    matrix=np.memmap(weights,dtype='<u2',mode='r',shape=tuple(metadata['shape']))
    raw=json.loads(Path(items_path).read_text());items=raw['items'] if isinstance(raw,dict) else raw
    vectors=np.load(vectors_path,allow_pickle=False);require(vectors.shape==(len(items),1024),'Cached features and states differ')
    states=[State.from_dict(r['state']) for r in items]
    result=project(vectors,matrix,metadata['think_end_id'],metadata['eos_id'],[s.reasoning[-1] for s in states])
    output=Path(output);require(not output.exists(),'Preserve prior confidence cache')
    np.save(output,np.c_[vectors,result],allow_pickle=False)
    record={'scope':'Causal frozen next-token head features from cached TRAINING vectors; no generation or correctness labels.',
        'input_vectors_sha256':digest(vectors_path),'input_items_sha256':digest(items_path),'head_tensor_sha256':metadata['tensor_sha256'],
        'output_sha256':digest(output),'shape':[len(items),1032],'features':list(FIELDS),
        'state_ids':[s.id for s in states],'source_sha256':digest(__file__),'new_gpu_forwards':0,'gold_labels_used':False}
    output.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n');return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('download','augment'));p.add_argument('--directory',required=True)
    p.add_argument('--vectors');p.add_argument('--items');p.add_argument('--output');a=p.parse_args()
    r=download(a.directory) if a.stage=='download' else augment(a.vectors,a.items,a.directory,a.output)
    print(json.dumps({k:r[k] for k in ('model_id','revision','tensor_sha256','shape','new_gpu_forwards','gold_labels_used') if k in r}))
