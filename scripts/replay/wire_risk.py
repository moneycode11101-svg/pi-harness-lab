"""Stress tests: common vs differential service misses, applied to stored cache-read counts."""
import json,sys,statistics
from pathlib import Path
from wire_model import PPM,read,tag
BASE=Path(__file__).resolve().parent
def effect(paths,ppm,common):
    ref=[];alt=[]
    for a,b,_ in paths:
        ref.append(a[0]+a[2]+(a[1]*ppm//1000000 if common else 0))
        alt.append(b[0]+b[2]+b[1]*ppm//1000000)
    rates=[100*(x-y)/x for x,y in zip(ref,alt)]
    return dict(wins=sum(x>0 for x in rates),losses=sum(x<0 for x in rates),median=statistics.median(rates),
                average_ref=sum(ref)/len(ref),average_alt=sum(alt)/len(alt))
def results():
    raw=read('wirebatch/results.json')
    aggregate=read('wirebatch/scores.json')
    result={}
    for key,paths in raw.items():
        item={}
        for ppm in PPM:
            offset=effect(paths,ppm,False)
            reference=aggregate[key]['pack'][str(ppm)]
            for col in ('median','wins','losses'):assert reference[col]==offset[col]
            common=effect(paths,ppm,True)
            if not ppm:assert common==offset
            item[str(ppm)]=[common['median'],common['wins'],common['losses']]
        result[key]=item
    return result
if __name__=='__main__':
    data=results()
    if sys.argv[1:]==['--store']:
        with (BASE/'wire_shared.json').open('x')as f:json.dump(data,f,separators=(',',':'))
    else:assert data==read('wire_shared.json')
    print('common and extra read costs verified',len(data)*len(PPM))
