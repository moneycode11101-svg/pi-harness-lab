"""External LoCoMo evidence transfer. No answer generation, image requests or text export."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import hashlib,sys,time,json,re
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from public_policy import CONTROL,rankers,choose,selftest
from public_wire import pack,unpack,check_wire,tagged
from public_data import CACHE,HERE,sha,DATA
from public_index import lexical,bm
REV='cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc'
BLOB='d95b872480b413d935821fdc3c84f8a8f5f29e73'
LENGTH=2805274
URL='https://raw.githubusercontent.com/snap-research/locomo/'+REV+'/data/locomo10.json'
CAPS=(2000,8000)
def get(p):return json.loads((HERE/p).read_bytes())
def acquire():
    import requests
    response=requests.get(URL,timeout=(15,90))
    assert response.status_code==200,response.status_code
    payload=response.content
    assert len(payload)==LENGTH
    check=hashlib.sha1(('blob '+str(len(payload))+chr(0)).encode()+payload).hexdigest()
    assert check==BLOB
    return json.loads(payload),hashlib.sha256(payload).hexdigest()
def tables(sample):
    data=sample['conversation']
    speakers=[data['speaker_a'],data['speaker_b']]
    assert len(set(speakers))==2
    nums=sorted(int(k[8:])for k in data if re.fullmatch('session_[0-9]+',k))
    messages=[];rows=[];groups=[];mapping=defaultdict(list)
    for i in nums:
        stamp=str(data[f'session_{i}_date_time'])
        for j,line in enumerate(data[f'session_{i}'],1):
            speaker=line['speaker']
            assert speaker in speakers
            text=speaker+': '+line['text']
            mapping[line['dia_id']].append(len(messages))
            rows.append((i,stamp,j,speakers.index(speaker)))
            groups.append(nums.index(i))
            messages.append(text)
    return messages,rows,groups,mapping
def eligible(sample,mapping):
    retained={};counts=Counter()
    for j,x in enumerate(sample['qa']):
        label=int(x['category'])
        if label==5:counts['adversarial']+=1;continue
        assert label in (1,2,3,4)
        ev=x.get('evidence')
        if not ev:counts['empty']+=1;continue
        if not isinstance(ev,list)or not all(type(k)==str and len(mapping.get(k,()))==1 for k in ev):
            counts['ambiguous']+=1;continue
        targets={mapping[k][0]for k in ev}
        retained[j]=(x['question'],targets,label)
        counts['eligible']+=1
    assert sum(counts.values())==len(sample['qa'])
    return retained,dict(counts)
def encoder():
    import torch
    from transformers import AutoModel,AutoTokenizer
    assert torch.cuda.is_available()and'T4'in torch.cuda.get_device_name()
    torch.set_num_threads(2)
    for file,sig in get('public0/public.json')['files'].items():
        if file!=DATA:assert sha(CACHE/'bge'/file)==sig
    tok=AutoTokenizer.from_pretrained(str(CACHE/'bge'),local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(str(CACHE/'bge'),local_files_only=True,trust_remote_code=False,use_safetensors=True)
    model.eval().to('cuda').half()
    def encode(text):
        order=sorted(range(len(text)),key=lambda i:len(text[i]))
        vectors=np.empty((len(text),384),np.float16)
        with torch.inference_mode():
            for j in range(0,len(order),96):
                idx=order[j:j+96]
                b=tok([text[k]for k in idx],padding=True,truncation=True,max_length=256,return_tensors='pt',pad_to_multiple_of=8)
                y=model(**{k:v.to('cuda')for k,v in b.items()}).last_hidden_state[:,0,:].float()
                vectors[idx]=torch.nn.functional.normalize(y,p=2,dim=1).cpu().numpy()
        assert np.isfinite(vectors).all()
        return vectors.astype(np.float32)
    return encode
def grade(sample,group,encode,tokens,winner):
    msgs,info,sids,mapping=tables(sample)
    qs,counts=eligible(sample,mapping)
    prefix='Represent this sentence for searching relevant passages: '
    n=len(msgs)
    vectors=encode(msgs+[prefix+t[0]for t in qs.values()])
    texts=[];users=[];size=[]
    for whom in (0,1):
        arr=[(i,day,j,'user'if s==whom else'assistant',m)for(i,day,j,s),m in zip(info,msgs)]
        texts.append(arr)
        users.append([int(s==whom)for i,day,j,s in info])
        size.append(list(map(tokens,tagged(arr))))
    assert size[0]==size[1]
    cases=[]
    for h,(item,(query,gold,category))in enumerate(qs.items()):
        cos=(vectors[:n]@vectors[n+h]).astype(np.float64)
        words=bm(lexical(query,msgs))
        signals=np.round(np.stack([words,cos]),7).tolist()
        row=dict(group=group,i=item,gold=len(gold),role=len({info[g][3]for g in gold}),kind=category,scores={},wire=[])
        chosen={}
        for orient in (0,1):
            rank=rankers([*signals,users[orient]],sids)
            for method in (*CONTROL,winner):
                vals=[]
                for cap in CAPS:
                    subset,cost=choose(rank,users[orient],size[orient],cap,method)
                    vals.append([int(gold<=subset),len(gold&subset),cost,len(subset)])
                    if method==winner:
                        if orient==0:
                            chosen[cap]=subset
                            originals=[texts[0][i]for i in sorted(subset)]
                            old=tokens(''.join(tagged(originals)))
                            packed=pack(originals)
                            assert unpack(packed)==originals
                            row['wire'].append([old,tokens(packed)])
                        else:assert chosen[cap]==subset
                row['scores'].setdefault(method,[]).append(vals)
        cases.append(row)
    return dict(counts=counts,messages=n,sessions=len(set(sids)),tokens=sum(size[0]),rows=cases)
def main(dest):
    import tiktoken
    selftest();check_wire()
    start=time.perf_counter()
    assert sha(HERE/'public9/chosen.json')==get('public_lock.json')['chosen']
    assert get('public10/evidence.json')['lock']==sha(HERE/'public_lock.json')
    assert sha(HERE/'public_policy.py')==get('public_spec.json')['code']['public_policy.py']
    assert sha(HERE/'public_wire.py')==get('public_spec.json')['code']['public_wire.py']
    winner=get('public9/chosen.json')['config']['winner']
    assert winner=='mix-split'
    records,digest=acquire()
    assert len(records)==10
    enc=tiktoken.get_encoding('o200k_base')
    tokens=lambda x:len(enc.encode_ordinary(x))
    embed=encoder();parts=[]
    for group,sample in enumerate(records):
        part=grade(sample,group,embed,tokens,winner)
        parts.append(part)
        print('verified conversation',group+1,part['counts'],round(time.perf_counter()-start,1),flush=True)
    data=dict(parts=parts,caps=CAPS,revision=REV,blob=BLOB,dataset=digest,code=sha(HERE/'public_external.py'),
              spec=sha(HERE/'public_external_spec.json'),lock=sha(HERE/'public_lock.json'),winner=winner,seconds=time.perf_counter()-start)
    dest.mkdir(exist_ok=False)
    (dest/'external.json').write_text(json.dumps(data,separators=(',',':'),sort_keys=True))
    print('finished',data['seconds'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
