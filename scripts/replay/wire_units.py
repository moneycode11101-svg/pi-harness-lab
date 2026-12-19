"""Calibrate o200k_base against synthetic pass 9 and test the one-row edge case."""
import json,sys,hashlib
from pathlib import Path
from public_wire import pack,unpack,tagged,check_wire
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(dest):
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base')
    units=lambda s:len(enc.encode_ordinary(s))
    check_wire()
    example=json.loads((ROOT/'wire_examples.json').read_bytes())
    old=example['old'];new=example['new'];events=example['events']
    assert len(old)==len(new)==len(events)==4 and sum(map(len,events))==20
    all_sizes={'single':[],'two':[],'multi':[]}
    check=[]
    for a,b,records in zip(old,new,events):
        seq=list(map(tuple,records))
        assert unpack(pack(seq))==seq and pack(seq)in b and ''.join(tagged(seq))in a
        check.append([units(a),units(b),units(a)-units(b)])
        def lengths(section):
            body=pack(section)
            assert unpack(body)==section
            return [units(''.join(tagged(section))),units(body)]
        for row in seq:all_sizes['single'].append(lengths([row]))
        for i in range(1,len(seq)):
            if seq[i-1][0]==seq[i][0]:all_sizes['two'].append(lengths(seq[i-1:i+1]))
        if seq:all_sizes['multi'].append(lengths(seq))
    results={'pairs':all_sizes,'raw':check,'source':sha(ROOT/'wire_examples.json'),'code':sha(ROOT/'wire_units.py'),'tokenizer':tiktoken.__version__}
    dest.mkdir(exist_ok=False)
    (dest/'units.json').write_text(json.dumps(results))
    print({k:len(v)for k,v in all_sizes.items()},[x[2]for x in check])
if __name__=='__main__':main(Path(sys.argv[1]))
