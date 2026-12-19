"""Prepare the training and development distractors separately, without running a retrieval policy."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
from pathlib import Path
import sys,json,time,collections
import numpy as np
from public_data import HERE,CACHE,sha,DATA
from public_encoder import enc_inputs,input_digest
from public_long import select,key,stream,fetch
from public_index import features,labels
from public_tune import read_features
from public_length import tagged_lengths
def metadata(p):
    return json.loads((HERE/p).read_bytes())
def collect(enc):
    started=time.perf_counter()
    rows,held=select()
    samples={v['question_id']:j for j,v in enumerate(rows)if v['question_id']not in held}
    assert len(samples)==269
    expected=metadata('public5/index.json')
    assert expected['extra']==sha(CACHE/'extra.jsonl')
    base,q=enc_inputs(rows)
    assert input_digest(list(base)+q)==metadata('public1/encoder.json')['digest']
    table={key(t):j for j,t in enumerate(base)}
    with (CACHE/'extra.jsonl').open()as files:
        for line in files:
            k=key(json.loads(line)[0])
            assert k not in table
            table[k]=len(table)
    old=len(table)
    assert old==len(base)+expected['stats']['extra']
    del base
    ledger=collections.Counter()
    fresh=CACHE/'pool.jsonl'
    data=CACHE/'pool_rows.jsonl'
    with fresh.open('x',encoding='utf8')as add, data.open('x',encoding='utf8')as on_disk:
        for item in stream(fetch()):
            name=item['question_id']
            if name not in samples:continue
            i=samples.pop(name)
            assert rows[i]['question']==item['question']
            assert set(item['answer_session_ids'])==set(rows[i]['answer_session_ids'])
            for session in item['haystack_sessions']:
                for t in session:
                    s=t['content']
                    k=key(s)
                    if k not in table:
                        table[k]=len(table)
                        add.write(json.dumps([s,len(enc.encode_ordinary(s))],ensure_ascii=False)+'\n')
                    t['idx']=table[k]
                    ledger['turns']+=1
                    ledger['reused']+=int(t['idx']<old)
                ledger['sessions']+=1
            on_disk.write(json.dumps([i,item],ensure_ascii=False,separators=(',',':'))+'\n')
            ledger['questions']+=1
            if ledger['questions']%50==0:print('indexed',ledger['questions'],len(table)-old,round(time.perf_counter()-started,1),flush=True)
    assert not samples and ledger['questions']==269
    result=dict(pool=sha(fresh),raw=sha(data),new=len(table)-old,old=old,counts=dict(ledger),seconds=time.perf_counter()-started)
    print('new messages',result['new'],flush=True)
    return result
def encode(meta):
    import torch
    from transformers import AutoModel,AutoTokenizer
    assert torch.cuda.is_available()and 'T4'in torch.cuda.get_device_name()
    torch.set_num_threads(2)
    start=time.perf_counter()
    assert meta['pool']==sha(CACHE/'pool.jsonl')
    base=json.loads((HERE/'public0/public.json').read_bytes())
    for name,digest in base['files'].items():
        if name!=DATA:assert sha(CACHE/'bge'/name)==digest
    tokenizer=AutoTokenizer.from_pretrained(str(CACHE/'bge'),local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(str(CACHE/'bge'),local_files_only=True,use_safetensors=True,trust_remote_code=False)
    model.eval().to('cuda').half()
    total=meta['new']
    print('new public messages',total,flush=True)
    assert not (CACHE/'pool.npy').exists()
    vectors=np.lib.format.open_memmap(CACHE/'pool.npy',mode='w+',dtype=np.float16,shape=(total,384))
    lengths=np.empty(total,dtype=np.int32)
    offset=batches=pieces=cap=0
    with (CACHE/'pool.jsonl').open(encoding='utf8')as stream, torch.inference_mode():
        while offset<total:
            take=min(90000,total-offset)
            group=[json.loads(next(stream))for _ in range(take)]
            lengths[offset:offset+take]=[s[1]for s in group]
            order=sorted(range(take),key=lambda i:len(group[i][0]))
            for j in range(0,take,96):
                idx=order[j:j+96]
                batch=[group[i][0]for i in idx]
                b=tokenizer(batch,padding=True,truncation=True,max_length=256,return_tensors='pt',pad_to_multiple_of=8)
                counts=b['attention_mask'].sum(dim=1);cap+=int((counts==256).sum());pieces+=int(counts.sum())
                v=model(**{k:t.to('cuda')for k,t in b.items()}).last_hidden_state[:,0,:].float()
                y=torch.nn.functional.normalize(v,p=2,dim=1).cpu().numpy()
                assert np.isfinite(y).all()
                vectors[np.asarray(idx)+offset]=y
                batches+=1
                if batches%400==0:print('encoded',min(total,batches*96),'of',total,round(time.perf_counter()-start,1),flush=True)
            offset+=take
            vectors.flush()
            del group
        assert next(stream,None)is None
    np.save(CACHE/'pool_sizes.npy',lengths,allow_pickle=False)
    status={'code':sha(HERE/'public_pool.py'),'model':sha(CACHE/'bge/model.safetensors'),'count':total,'words':pieces,'capped':cap,
            'digest':sha(CACHE/'pool.npy'),'lengths':sha(CACHE/'pool_sizes.npy'),'seconds':time.perf_counter()-start}
    print('pool completed',total,status['seconds'],flush=True)
    return status

def prepare(info,enc):
    start=time.perf_counter()
    one=metadata('public1/encoder.json')
    two=metadata('public6/more.json')
    assert one['scores']==sha(CACHE/'vectors.npy')and one['lengths']==sha(CACHE/'lengths.npy')
    for series,meta in [('extra',two),('pool',info['more'])]:
        assert sha(CACHE/(series+'.npy'))==meta['digest']and sha(CACHE/(series+'_sizes.npy'))==meta['lengths']
    assert info['index']['raw']==sha(CACHE/'pool_rows.jsonl')
    initial=read_features()
    load=lambda f:np.load(CACHE/f,mmap_mode='r',allow_pickle=False)
    v=load('vectors.npy')
    mat=np.concatenate([v[:one['texts']],load('extra.npy'),load('pool.npy')])
    lengths=np.concatenate([load('lengths.npy'),load('extra_sizes.npy'),load('pool_sizes.npy')])
    assert len(mat)==len(lengths)==info['index']['old']+info['index']['new']
    counts=collections.Counter()
    hashes={}
    for side in ('train','dev'):
        dest=CACHE/('long_'+side+'.jsonl')
        with (CACHE/'pool_rows.jsonl').open(encoding='utf8')as source,dest.open('x',encoding='utf8')as output:
            for line in source:
                i,raw=json.loads(line)
                u=initial[i]
                assert u['side']in('train','dev')and u['number']==i
                if u['side']!=side:continue
                table={t['content']:t['idx']for s in raw['haystack_sessions']for t in s}
                clean=[[dict(content=t['content'],role=t['role'])for t in s]for s in raw['haystack_sessions']]
                f=features(raw['question'],clean,table,mat,v[one['texts']+i],lengths)
                f['length']=tagged_lengths(raw,enc)
                j=labels(raw)
                output.write(json.dumps(dict(i=i,group=u['group'],judge=j,features=f),separators=(',',':'))+'\n')
                counts[side]+=1
                if counts[side]%35==0:print(side,counts[side],round(time.perf_counter()-start,1),flush=True)
        hashes[side]=sha(dest)
    assert counts==dict(train=183,dev=86)
    return dict(files=hashes,counts=dict(counts),seconds=time.perf_counter()-start)
def main(dest):
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base')
    register=CACHE/'pool_index.json'
    record=CACHE/'pool_encode.json'
    if not register.exists():register.write_text(json.dumps(collect(enc)))
    index=json.loads(register.read_bytes())
    if not record.exists():record.write_text(json.dumps(encode(index)))
    info=dict(index=index,more=json.loads(record.read_bytes()),code=sha(HERE/'public_pool.py'),plan=sha(HERE/'public_extension_plan.json'))
    info['features']=prepare(info,enc)
    dest.mkdir(exist_ok=False)
    (dest/'pool.json').write_text(json.dumps(info))
    print('ready',info['features']['counts'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
