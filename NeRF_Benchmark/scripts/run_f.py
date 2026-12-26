"""Run from NeRF_Benchmark. Generate sources first using f_objects.py."""
import sys, hashlib, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'transfer'))
import tracks as b
import torch
from learning import pretrain

root=Path('experiments/track_f')
p2=Path('experiments/transfer/shared/d3e84a76e879c1b3/initial.pt')
sources={'F4':['f_geometry'],'F5':['f_appearance'],'F6':['f_geometry','f_appearance']}

def run(tag,target):
    b.guard()
    folder=root/(tag+'-'+target)
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'result.json').exists(): return
    sys.argv=['tracks','P0',target,'--steps','1000']
    a=b.arguments()
    a.kind='P0' if tag=='F0' else 'P2'
    initial=None
    if tag=='F1':
        assert hashlib.sha256(p2.read_bytes()).hexdigest()=='41b3f208a9432170c80256919697077f5c61337bc337971bdd7509501bcce40a'
        initial=torch.load(p2,map_location='cpu',weights_only=True)
    if tag in sources:
        base=root/tag
        base.mkdir(exist_ok=True)
        a.sources=sources[tag]
        data=[b.dataset(a,s) for s in a.sources]
        for i,d in enumerate(data): d.trace=base/f'{i}.jsonl'
        b.write(base/'sources.json',[b.records(d) for d in data])
        b.reset(a.seed)
        print('pretrain',tag,flush=True)
        initial=pretrain(a,'P2',data,base,b.checkpoint,b.guard)
    D=b.dataset(a,target)
    D.trace=folder/'frames.jsonl'
    b.reset(a.seed)
    scene=b.Scene(a,D,'P2')
    torch.cuda.reset_peak_memory_stats()
    seconds=b.adapt(scene,a,folder,'S0',initial)
    rec=dict(id='track_f_'+folder.name,variant=tag,target=target,seconds=seconds,
             peak_MB=torch.cuda.max_memory_allocated()/1e6,pre_seconds=initial['seconds'] if initial else 0,
             settings=vars(a),**b.records(D))
    b.score.evaluate(D,scene,rec)
    assert [v['index'] for v in rec['views']]==D.ids['test']
    b.write(folder/'result.json',rec)

if __name__=='__main__':
    lock=b.acquire()
    tags=sys.argv[1:] or ['F0','F0a','F1','F4','F5','F6']
    for target in ['newcap_v1','lego']:
        for tag in tags:
            assert tag in ['F0','F0a','F1',*sources]
            run(tag,target)
