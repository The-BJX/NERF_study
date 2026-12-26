"""F2: fixed source checkpoints, paired adaptation seeds. Run from NeRF_Benchmark."""
from run_f import b, torch, p2, hashlib, sys, Path, pretrain
import json
root=Path('experiments/track_f2')
sources={'F2':['chair'],'F3':['materials'],'F7':['drums','ficus']}
fixed={'F1':p2,**{k:Path('experiments/track_f')/k/'initial.pt' for k in ['F4','F5','F6']}}
def args(target,seed):
    sys.argv=['tracks','P0',target,'--steps','3000','--seed',str(seed),'--chunk','8192','--save-every','1000']
    return b.arguments()

def initial(tag):
    if tag=='F0': return None
    if tag in fixed:
        path=fixed[tag]
        if tag=='F1': assert hashlib.sha256(path.read_bytes()).hexdigest()=='41b3f208a9432170c80256919697077f5c61337bc337971bdd7509501bcce40a'
        return torch.load(path,map_location='cpu',weights_only=True)
    a=args('newcap_v1',206)
    a.kind='P2'
    a.sources=sources[tag]
    base=root/tag
    base.mkdir(exist_ok=True,parents=True)
    data=[b.dataset(a,s) for s in a.sources]
    for i,d in enumerate(data): d.trace=base/f'{i}.jsonl'
    b.write(base/'sources.json',[b.records(d) for d in data])
    b.reset(206)
    return pretrain(a,'P2',data,base,b.checkpoint,b.guard)

def run(tag,target,seed):
    b.guard()
    folder=root/f'{target}-{seed}-{tag}'
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'result.json').exists(): return
    print(folder,flush=True)
    init=initial(tag)
    a=args(target,seed)
    a.kind='P0' if tag=='F0' else 'P2'
    D=b.dataset(a,target)
    D.trace=folder/'frames.jsonl'
    b.reset(seed)
    scene=b.Scene(a,D,'P2')
    torch.cuda.reset_peak_memory_stats()
    seconds=b.adapt(scene,a,folder,'S0',init)
    rec=dict(id='track_f2_'+folder.name,variant=tag,target=target,seconds=seconds,
             peak_MB=torch.cuda.max_memory_allocated()/1e6,pre_seconds=init['seconds'] if init else 0,
             settings=vars(a),source=str(fixed.get(tag,sources.get(tag))),**b.records(D))
    b.score.evaluate(D,scene,rec)
    assert [v['index'] for v in rec['views']]==D.ids['test']
    b.write(folder/'result.json',rec)

if __name__=='__main__':
    lock=b.acquire()
    b.INTERVAL=500
    tags=sys.argv[1:] or ['F0','F1','F6','F2','F3','F4','F5','F7']
    for seed in [206,207,208]:
        for target in ['newcap_v1','lego']:
            for tag in tags: run(tag,target,seed)
