"""Local T4 features for a frozen public corpus. No public text is exported."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import json,time,sys,hashlib,warnings,importlib.metadata
from pathlib import Path
from public_data import CACHE,read,sha,FIXED,DATA,HERE
import numpy as np
def enc_inputs(collection):
    paragraphs={}
    for x in collection:
        if x['question_id'].endswith('_abs'):continue
        for session in x['haystack_sessions']:
            for t in session:
                s=t['content']
                if s not in paragraphs:paragraphs[s]=len(paragraphs)
    questions=[r['question']for r in collection if not r['question_id'].endswith('_abs')]
    intro='Represent this sentence for searching relevant passages: '
    return paragraphs,[intro+q for q in questions]
def input_digest(texts):
    h=hashlib.sha256()
    for t in texts:h.update(hashlib.sha256(t.encode('utf8')).digest())
    return h.hexdigest()
def main(dest):
    import torch
    import tiktoken
    import transformers
    from transformers import AutoModel,AutoTokenizer
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
    torch.set_num_threads(2)
    start=time.perf_counter()
    baseline=json.loads((HERE/'public0/public.json').read_bytes())
    for name,check in baseline['files'].items():
        assert sha(CACHE/name if name==DATA else CACHE/'bge'/name)==check
    enc=tiktoken.get_encoding('o200k_base')
    tokenizer=AutoTokenizer.from_pretrained(str(CACHE/'bge'),local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(str(CACHE/'bge'),local_files_only=True,use_safetensors=True,trust_remote_code=False)
    model.eval().to('cuda').half()
    m,q=enc_inputs(read())
    keys=list(m)+q
    assert len(m)==baseline['uniqueTurns'] and len(q)==470
    order=sorted(range(len(keys)),key=lambda j:len(keys[j]))
    print('loaded',len(m),len(q),type(model).__name__,flush=True)
    result=np.empty((len(keys),384),dtype=np.float16)
    steps=wordpieces=trimmed=0
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for i in range(0,len(keys),96):
            idx=order[i:i+96]
            batch=[keys[j]for j in idx]
            box=tokenizer(batch,padding=True,truncation=True,max_length=256,return_tensors='pt',pad_to_multiple_of=8)
            valid=box['attention_mask'].sum(dim=1)
            trimmed+=int((valid==256).sum());wordpieces+=int(valid.sum())
            v=model(**{k:t.to('cuda')for k,t in box.items()}).last_hidden_state[:,0,:].float()
            y=torch.nn.functional.normalize(v,p=2,dim=1).cpu().numpy()
            assert np.isfinite(y).all()
            result[idx]=y
            steps+=1
            if steps%200==0:print('batch',steps,'of',(len(keys)+95)//96,'elapsed',round(time.perf_counter()-start,1),flush=True)
    print('encoded',steps,wordpieces,'seconds',round(time.perf_counter()-start,1),flush=True)
    np.save(CACHE/'vectors.npy',result,allow_pickle=False)
    sizes=np.asarray([len(enc.encode_ordinary(t))for t in m],dtype=np.int32)
    np.save(CACHE/'lengths.npy',sizes,allow_pickle=False)
    stats={'versions':{n:importlib.metadata.version(n)for n in ('torch','tiktoken','transformers','numpy','safetensors')},
     'digest':input_digest(keys),'texts':len(m),'questions':len(q),'code':sha(HERE/'public_encoder.py'),
     'accelerator':torch.cuda.get_device_name(),'wordpieces':wordpieces,'batches':steps,
     'at_cap':trimmed,'unique_token_sum':int(sizes.sum()),'width':result.shape[1],
     'scores':sha(CACHE/'vectors.npy'),'lengths':sha(CACHE/'lengths.npy'),
     'seconds':time.perf_counter()-start,'peak':torch.cuda.max_memory_allocated()}
    dest.mkdir(exist_ok=False)
    (dest/'encoder.json').write_text(json.dumps(stats))
    print('finished',stats['seconds'],stats['peak'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
