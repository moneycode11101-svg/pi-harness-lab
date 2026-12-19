"""One evaluation of locked role protections on the longer M histories of S-dev."""
from public_choose import HERE,Path,CACHE,read,sha,dataset,grade,precheck,sys,json,time
from public_policy import CAPS,CONTROL,comparison,decide
from public_wire import fields,pack,unpack,tagged,check_wire
def main(dest):
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base')
    precheck();check_wire()
    lock=read(HERE/'public_lock.json')
    assert sha(HERE/'public9/chosen.json')==lock['chosen']
    bundle=read(HERE/'public9/chosen.json')
    assert bundle['spec']==sha(HERE/'public_spec.json')
    assert bundle['pool']==sha(HERE/'public8/pool.json')
    assert bundle['config']==decide(bundle['rows'])
    winner=bundle['config']['winner']
    names=list(dict.fromkeys((*CONTROL,winner)))
    start=time.perf_counter();out={};selected={}
    for row in dataset('dev'):
        result,selections=grade(row,names,keep=True)
        i=result['i']
        out[i]=result
        selected[i]=selections[winner]
    assert len(out)==86 and not set(r['group']for r in bundle['rows']).intersection(r['group']for r in out.values())
    print('dev locked comparison complete',len(out),round(time.perf_counter()-start,1),flush=True)
    index=read(HERE/'public8/pool.json')['index']
    raw=CACHE/'pool_rows.jsonl'
    assert index['raw']==sha(raw)
    tokens=lambda s:len(enc.encode_ordinary(s))
    with raw.open()as source:
        for line in source:
            i,record=json.loads(line)
            if i not in selected:continue
            source_rows=fields(record,selected.pop(i))
            lines=tagged(source_rows);original=''.join(lines)
            serialized=pack(source_rows)
            assert unpack(serialized)==source_rows
            amount=out[i]['v'][winner][1]
            assert len(source_rows)==amount[3]and sum(map(tokens,lines))==amount[2]
            out[i]['wire']=[tokens(original),tokens(serialized),len(set(t[0]for t in source_rows))]
    assert not selected
    rows=[out[i]for i in sorted(out)]
    result=dict(rows=rows,scores={name:[comparison(rows,name,j)for j in range(4)]for name in names},caps=CAPS,winner=winner,
                lock=sha(HERE/'public_lock.json'),spec=sha(HERE/'public_spec.json'),seconds=time.perf_counter()-start)
    dest.mkdir(exist_ok=False)
    (dest/'evidence.json').write_text(json.dumps(result,separators=(',',':'),sort_keys=True))
    print('confirmed',winner,len(rows),sha(dest/'evidence.json'),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
