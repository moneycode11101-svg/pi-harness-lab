"""Bounded-memory preparation of the larger variant. Only keep the 201 previously held questions."""
from pathlib import Path
import hashlib,json,sys,time,collections,os
from public_data import CACHE,HERE,sha,read,DREV
from public_encoder import enc_inputs,input_digest
import numpy as np
MFILE='longmemeval_m_cleaned.json'
SIZE=2737100077
DIGEST='9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f'
def fetch():
    import requests,tempfile
    file=CACHE/MFILE
    if not file.exists():
        for attempt in range(3):
            try:
                url='https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/'+DREV+'/'+MFILE
                with requests.get(url,stream=True,timeout=(30,120))as response:
                    if response.status_code!=200:print('status',response.status_code,flush=True);continue
                    with tempfile.NamedTemporaryFile(dir=CACHE,delete=False)as f:
                        for blob in response.iter_content(1<<20):
                            if f.tell()+len(blob)>SIZE:raise ValueError('size')
                            f.write(blob)
                    p=Path(f.name)
                    if p.stat().st_size!=SIZE or sha(p)!=DIGEST:
                        p.unlink();continue
                    os.replace(p,file);break
            except Exception as e:print(type(e).__name__,flush=True)
    if not file.is_file()or file.stat().st_size!=SIZE or sha(file)!=DIGEST:raise ValueError('public variant')
    print('M verified',SIZE,DIGEST[:12],flush=True)
    return file
def stream(path):
    decoder=json.JSONDecoder()
    with path.open(encoding='utf8')as f:
        b=f.read(1<<23).lstrip();assert b.startswith('[')
        b=b[1:]
        while True:
            b=b.lstrip()
            if b.startswith(']'):
                assert not b[1:].strip() and not f.read().strip()
                break
            if b.startswith(','):b=b[1:].lstrip()
            while True:
                if len(b)<2**22:b+=f.read(2**23)
                b=b.lstrip()
                if b.startswith(']'):break
                try:item,j=decoder.raw_decode(b)
                except json.JSONDecodeError:
                    part=f.read(2**23)
                    if not part or len(b)>80_000_000:raise
                    b+=part
                else:
                    yield item;b=b[j:];break
def key(t):return hashlib.sha256(t.encode()).digest()
def select():
    rows=[r for r in read()if not r['question_id'].endswith('_abs')]
    metrics=json.loads((HERE/'public4/metrics.json').read_bytes())['rows']
    assert len(metrics)==len(rows)==470
    positions={rows[r['i']]['question_id']:r['i']for r in metrics if r['part']=='test'}
    assert len(positions)==201
    return rows,positions
def main(dest):
    import tiktoken
    token=tiktoken.get_encoding('o200k_base')
    started=time.perf_counter()
    src=fetch()
    rows,positions=select()
    m,q=enc_inputs(rows)
    assert input_digest(list(m)+q)==json.loads((HERE/'public1/encoder.json').read_bytes())['digest']
    index={key(t):i for i,t in enumerate(m)}
    old=len(index)
    assert old==len(m)
    signatures={r['question_id']:(r['question'],set(r['answer_session_ids']))for r in rows}
    del m,rows
    stats=collections.Counter();found=set()
    textfile=CACHE/'extra.jsonl';linefile=CACHE/'held.jsonl'
    with textfile.open('w',encoding='utf8')as new, linefile.open('w',encoding='utf8')as held:
        for a,r in enumerate(stream(src)):
            stats['total']+=1;name=r['question_id']
            if name not in positions:continue
            assert name not in found;found.add(name)
            k=positions[name]
            question,gold=signatures[name]
            stats['matched_text']+=int(question==r['question'])
            stats['matched_gold']+=int(gold==set(r['answer_session_ids']))
            stats['matched_both']+=int(question==r['question']and gold==set(r['answer_session_ids']))
            stats['questions']+=1
            stats['sessions']+=len(r['haystack_sessions'])
            orig=r['haystack_sessions']
            nturns=sum(map(len,orig));stats['turns']+=nturns
            for session in orig:
                for t in session:
                    text=t['content'];dig=key(text)
                    if dig not in index:
                        index[dig]=len(index)
                        new.write(json.dumps([text,len(token.encode_ordinary(text))],ensure_ascii=False)+'\n')
                    idx=index[dig]
                    stats['reuse']+=int(idx<old)
                    t['idx']=idx
            held.write(json.dumps([k,r],ensure_ascii=False,separators=(',',':'))+'\n')
            if len(found)%25==0:print('indexed',len(found),len(index)-old,round(time.perf_counter()-started,1),flush=True)
    assert found==set(positions)and stats['total']==500
    stats['extra']=len(index)-old
    dest.mkdir(exist_ok=False)
    out={'code':sha(HERE/'public_long.py'),'variant':DIGEST,'stats':dict(stats),'extra':sha(textfile),'held':sha(linefile),'seconds':time.perf_counter()-started}
    (dest/'index.json').write_text(json.dumps(out))
    print('M ready',dict(stats),out['seconds'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
