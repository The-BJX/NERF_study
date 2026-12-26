"""Frozen-volume signed corrections vs wall-time matched head-only fitting."""
from run_f2 import b,args,Path,torch as t,json
from learning import restore,update,snapshot,batch
import numpy as np,hashlib,copy,math
from torch import nn
root=Path('experiments/signed_color')
source=Path('experiments/showcase')
candidates=['scratch','jitter','P2','F6','F6T','G3','G3T','G5','G5T']
class Corrected(nn.Module):
    latent=local=False
    def __init__(self,m):
        super().__init__()
        self.base=m
        self.delta=nn.Sequential(nn.Linear(16+3+3+18,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,3)).cuda()
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.register_buffer('freq',t.tensor([2.,4.,8.],device='cuda')*math.pi)
    def forward(self,x,d):
        m=self.base
        with t.no_grad():
            h=m.features(x)
            sigma=m.sigma(x,h)
            direction=d*m.axis
            color=m.net.head_color(m.hidden(h,direction)).sigmoid()
            u=((x-m.net.norm_offset)*m.net.norm_scale-.5)*m.axis
            a=(u[...,None]*self.freq).flatten(-2)
            features=t.cat((h,direction,color,a.sin(),a.cos()),-1)
        return (color+.15*self.delta(features).tanh()).clamp(0,1),sigma
def run(name):
    p=root/name;p.mkdir(parents=True,exist_ok=True)
    a=args(name,206)
    D=b.dataset(a,name);D.trace=p/'loads.jsonl'
    s=b.Scene(a,D,'P2')
    base=s.model.requires_grad_(False)
    def load(k):
        src=source/(name+'-'+k)
        assert json.loads((src/'result.json').read_text())['ids']==D.ids
        z=t.load(src/'6000.pt',map_location='cpu',weights_only=True)
        assert set(z)==set(dict(base.named_parameters()))
        restore(base,z)
        s.model=base
        return z
    sel=p/'selection.json'
    if not sel.exists():
        scores={}
        for k in candidates:
            load(k)
            scores[k]=b.validate(s)
            print(name,k,scores[k],flush=True)
        b.write(sel,scores)
    scores=json.loads(sel.read_text())
    key=max(scores,key=scores.get)
    path=source/(name+'-'+key)/'6000.pt'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    print(name,'selected',key,flush=True)
    meta=dict(scene=name,baseline=key,checkpoint=str(path),sha256=digest,ids=D.ids,seed=206)
    val=D.ids['val'][0]
    with t.no_grad():
        load(key)
        ref=s.render(D.C[val])
    def fit(kind,target=None):
        q=p/kind;q.mkdir(exist_ok=True)
        if (q/'fit.json').exists():return json.loads((q/'fit.json').read_text())
        original=load(key)
        base.requires_grad_(False)
        b.reset(206)
        if kind=='residual':
            s.model=Corrected(base)
            train=s.model.delta
            lr=.001
        else:
            train=base.net.head_color.requires_grad_(True)
            lr=.001
        with t.no_grad():
            assert all(t.equal(x,y) for x,y in zip(ref,s.render(D.C[val])))
        opt=t.optim.Adam(train.parameters(),lr=lr,betas=(.9,.99))
        b.reset(206)
        seconds=0.;k=0;history=[];ids=[]
        while (k<1500 if target is None else seconds<target):
            start=b.sync()
            for _ in range(10):
                k+=1
                loss,i=batch(s,D.ids['train'],6000+k,False)
                update(loss,opt);ids.append(i)
            seconds+=b.sync()-start
            if k in [10,100,300,750,1500] or (target is not None and seconds>=target):
                with t.no_grad():
                    rgb,o,z=s.render(D.C[val])
                    assert t.equal(o,ref[1]) and t.equal(z,ref[2])
                    score=float(-10*(rgb-D.image(val,'val')[0]).square().mean().log10())
                    history.append(dict(step=k,seconds=seconds,val=score,loss=loss.item()))
                    b.score.png(q/f'{k}.png',rgb.cpu().numpy())
                    b.checkpoint(q/f'{k}.pt',train.state_dict())
        changed=[n for n,v in snapshot(base).items() if not t.equal(v,original[n])]
        assert not changed if kind=='residual' else changed and all(n.startswith('net.head_color.') for n in changed)
        assert set(ids)<=set(D.ids['train'])
        assert any(not t.equal(x,ref[0]) for x in [rgb])
        b.checkpoint(q/'final.pt',train.state_dict())
        row=dict(**meta,kind=kind,frames=ids,steps=k,seconds=seconds,history=history,lr=lr,parameters=sum(v.numel() for v in train.parameters()),validation=b.validate(s))
        b.write(q/'fit.json',row)
        print(name,kind,k,seconds,row['validation'],flush=True)
        return row
    res=fit('residual')
    fine=fit('finetune',res['seconds'])
    count=min(res['steps'],fine['steps'])
    assert res['frames'][:count]==fine['frames'][:count]
    assert abs(fine['seconds']/res['seconds']-1)<.02
    for kind in ['baseline','residual','finetune']:
        q=p/kind;q.mkdir(exist_ok=True)
        if (q/'result.json').exists():continue
        load(key);base.requires_grad_(False)
        if kind!='baseline':
            if kind=='residual':s.model=Corrected(base)
            train=s.model.delta if kind=='residual' else base.net.head_color
            train.load_state_dict(t.load(q/'final.pt',weights_only=True))
        r=dict(**meta,id='signed_'+name+'_'+kind,kind=kind)
        b.score.evaluate(D,s,r)
        assert [v['index'] for v in r['views']]==D.ids['test']
        if kind=='baseline':
            old=json.loads((path.parent/'result.json').read_text())['metrics']
            assert abs(old['psnr']-r['metrics']['psnr'])<.001
        else:
            for v in D.ids['test']:
                def geom(k):return np.load(Path('results/images')/('signed_'+name+'_'+k)/str(v)/'geom.npz')
                with geom('baseline') as l,geom(kind) as h:
                    assert all(np.array_equal(l[x],h[x]) for x in ['depth','opacity'])
        b.write(q/'result.json',r)
if __name__=='__main__':
    lock=b.acquire()
    for name in ['newcap_v1','lego']:run(name)
