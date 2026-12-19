"""Download fixed public data and tensor-only weights into a local scratch directory.
Generated summaries contain counts and hashes only. No external model service.
"""
import os,sys,json,hashlib,tempfile,collections,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
CACHE=HERE/'public_cache'
DATA='longmemeval_s_cleaned.json'
EMB='BAAI/bge-small-en-v1.5'
DREV='98d7416c24c778c2fee6e6f3006e7a073259d48f'
EREV='5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'
FIXED={DATA:(277383467,'d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'),
'model.safetensors':(133466304,'3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad'),
'config.json':(743,None),'special_tokens_map.json':(125,None),'tokenizer.json':(711396,None),'tokenizer_config.json':(366,None),'vocab.txt':(231508,None)}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def acquire(name,n,digest):
    import requests
    url='https://huggingface.co/'+('datasets/xiaowu0162/longmemeval-cleaned/resolve/'+DREV if name==DATA else EMB+'/resolve/'+EREV)+'/'+name
    dest=CACHE/name if name==DATA else CACHE/'bge'/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    if not dest.exists():
        error='unavailable'
        for _ in range(3):
            try:
                with requests.get(url,timeout=(20,90),stream=True)as r:
                    if r.status_code!=200:
                        error=str(r.status_code);continue
                    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False)as temp:
                        for block in r.iter_content(chunk_size=1024*512):
                            if temp.tell()+len(block)>n:raise ValueError('length')
                            temp.write(block)
                    path=Path(temp.name)
                    if path.stat().st_size!=n or (digest and sha(path)!=digest):
                        path.unlink();error='size/digest';continue
                    os.replace(path,dest)
                    break
            except Exception as exc:
                error=type(exc).__name__
        if not dest.exists():raise RuntimeError(name+' '+error)
    code=sha(dest)
    assert dest.stat().st_size==n and (not digest or digest==code)
    print('verified',name,n,code[:10],flush=True)
    return code
def read():
    p=CACHE/DATA
    if sha(p)!=FIXED[DATA][1]:raise ValueError('version')
    rows=json.loads(p.read_bytes())
    assert len(rows)==len({r['question_id']for r in rows})==500
    return rows
def main(folder):
    files={k:acquire(k,*v)for k,v in FIXED.items()}
    rows=read()
    q=[r for r in rows if not r['question_id'].endswith('_abs')]
    sessions=[s for r in q for s in r['haystack_sessions']]
    turns=[t for s in sessions for t in s]
    unique={t['content']for t in turns}
    metadata=dict(files=files,success=len(q),abstain=len(rows)-len(q),sessions=len(sessions),
         uniqueTurns=len(unique),uniqueChars=sum(map(len,unique)),turns=len(turns),
         types=collections.Counter(r['question_type']for r in q),
         n_gold=collections.Counter(len(set(r['answer_session_ids']))for r in q),
         invalid_labels=sum(not set(r['answer_session_ids']).issubset(r['haystack_session_ids'])for r in q),
         multi_ids=sum(len(set(r['haystack_session_ids']))!=len(r['haystack_session_ids'])for r in q),
         flags=collections.Counter('missing' if 'has_answer'not in t else str(t['has_answer'])for t in turns))
    print({k:v for k,v in metadata.items() if k!='files'},flush=True)
    try:
        import tiktoken
        enc=tiktoken.get_encoding('o200k_base')
        metadata['tokenizer']=[tiktoken.__version__,enc.name,len(enc.encode_ordinary('Hello'))]
    except Exception as error:print('tokenizer',type(error).__name__,flush=True)
    folder.mkdir(exist_ok=False)
    (folder/'public.json').write_text(json.dumps(metadata,sort_keys=True))
if __name__=='__main__':main(Path(sys.argv[1]))
