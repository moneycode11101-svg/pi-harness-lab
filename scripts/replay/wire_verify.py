"""Offline verification of the T4 comparison using a call-by-call ledger."""
from wire_model import inputs,experiments,series_for,TRIALS,replay,tag,sha,read,report,NAMES
import sys
def verify(all_paths=False):
    if not __debug__:raise ValueError('assertions required')
    inputs0=inputs()
    raw=read('wirebatch/results.json')
    info=read('wirebatch/metadata.json')
    assert info['paths']==TRIALS*3*len(experiments())==8064
    assert info['turns']==sum(t[0]*TRIALS*3 for t in experiments())==44352000
    assert set(raw)==set(map(tag,experiments()))
    assert all(sha(f)==sig for f,sig in info['sig'].items())
    assert report(raw)==read('wirebatch/scores.json')
    count=0
    for ix,t in enumerate(experiments()):
        for seed in range(TRIALS)if all_paths else [(ix+17)%TRIALS]:
            for j,name in enumerate(NAMES):
                x=replay(inputs0,*t,seed,name)
                assert x==raw[tag(t)][seed][j],(t,name,seed,x)
                count+=len(x)
    return count
if __name__=='__main__':
    print('wire replay verified',verify('--all'in sys.argv),'quantities')
