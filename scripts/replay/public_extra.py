"""Reuse identical public texts; embed only unseen M turns with the same BGE settings."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
from pathlib import Path
import sys,json,time
import numpy as np
from public_data import HERE,CACHE,sha,DATA
def main(dest):
    import torch
    from transformers import AutoModel,AutoTokenizer
    assert torch.cuda.is_available()and 'T4'in torch.cuda.get_device_name()
    torch.set_num_threads(2)
    start=time.perf_counter()
    meta=json.loads((HERE/'public5/index.json').read_bytes())
    assert meta['extra']==sha(CACHE/'extra.jsonl')
    base=json.loads((HERE/'public0/public.json').read_bytes())
    for name,digest in base['files'].items():
        if name!=DATA:assert sha(CACHE/'bge'/name)==digest
    tokenizer=AutoTokenizer.from_pretrained(str(CACHE/'bge'),local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(str(CACHE/'bge'),local_files_only=True,use_safetensors=True,trust_remote_code=False)
    model.eval().to('cuda').half()
    total=meta['stats']['extra']
    print('new public messages',total,flush=True)
    dest.mkdir(exist_ok=False)
    vectors=np.lib.format.open_memmap(CACHE/'extra.npy',mode='w+',dtype=np.float16,shape=(total,384))
    lengths=np.empty(total,dtype=np.int32)
    offset=batches=pieces=cap=0
    with (CACHE/'extra.jsonl').open(encoding='utf8')as stream, torch.inference_mode():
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
    np.save(CACHE/'extra_sizes.npy',lengths,allow_pickle=False)
    status={'code':sha(HERE/'public_extra.py'),'model':sha(CACHE/'bge/model.safetensors'),'count':total,'words':pieces,'capped':cap,
            'digest':sha(CACHE/'extra.npy'),'lengths':sha(CACHE/'extra_sizes.npy'),'seconds':time.perf_counter()-start}
    (dest/'more.json').write_text(json.dumps(status))
    print('extra completed',total,status['seconds'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
