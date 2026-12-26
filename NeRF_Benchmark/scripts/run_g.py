"""Track G1. Launch from NeRF_Benchmark using core Python."""
from run_f2 import b,args,torch as t,Path,json
from learning import batch,update,snapshot,restore
from f_objects import sdf,unit
import numpy as np
import torch.nn.functional as F
root=Path('experiments/track_g1')
targets=['newcap_v1','lego']
direct=['G1','G2','G3','G4']

def shade(p,n,d,kind):
    light=unit(np.array([.55,-.7,1.]))
    shade=.45+.55*np.maximum(n@light,0)[:,None]
    if kind=='geometry':
        rgb=np.array([[.23,.4,.52],[.8,.65,.4],[.22,.68,.66],[.74,.37,.21],
                      [.81,.72,.51],[.87,.29,.21],[.43,.65,.54]])[sdf(p,kind,True)]*shade
    else:
        x,y,z=p.T
        u=np.arctan2(y,x)
        band=np.clip(((z+1)*4).astype(int),0,7)
        col=np.array([[.1,.11,.17],[.94,.68,.21],[.14,.5,.7],[.98,.96,.85],
                      [.9,.23,.14],[.11,.71,.56],[.36,.12,.57],[.95,.66,.23]])[band]
        col[band==2]*=(.55+.45*np.cos(20*u+6*z))[band==2,None]
        col[band==3]*=np.where(np.sin(12*u)*np.sin(48*z)>0,1,.19)[band==3,None]
        col[band==4]*=(.68+.32*np.sin(8*x+np.cos(14*y)+15*z))[band==4,None]
        col[band==5]*=(.68+.32*x)[band==5,None]
        spec=np.maximum((unit(light-d)*n).sum(1),0)**np.array([12,55,30,1,1,16,72,9])[band]
        rgb=col*shade+(.88*spec*np.isin(band,[0,1,2,5,6,7]))[:,None]

    return rgb.clip(0,1)

def pool(kind):
    rng=np.random.default_rng(206)
    def dist(x): return sdf(x,kind)
    # Find boundary crossings on short random segments, including occluded surfaces.
    x=rng.uniform(-1.1,1.1,(500000,3))
    s=dist(x)
    inner=x[s<0]
    y=x+unit(rng.normal(size=x.shape))*.14
    cross=(s<0)!=(dist(y)<0)
    l,r=x[cross],y[cross]
    inside=dist(l)<0
    for _ in range(14):
        mid=(l+r)/2
        same=(dist(mid)<0)==inside
        l[same]=mid[same]
        r[~same]=mid[~same]
    p=(l+r)/2
    assert abs(dist(p)).max()<1e-5 and len(p)>5000
    n=unit(np.stack([dist(p+e)-dist(p-e) for e in np.eye(3)*.0004],1))
    # Four independent incident camera directions per point.
    p,n=np.tile(p,(4,1)),np.tile(n,(4,1))
    d=unit(rng.normal(size=p.shape))
    d=np.where((n*d).sum(1,keepdims=True)>0,-d,d)
    c=shade(p,n,d,kind)
    near=p+n*rng.normal(size=(len(p),1))*.05
    uniform=rng.uniform(-1.5,1.5,(180000,3))
    points=np.concatenate([p,near,inner,uniform])
    # Local first-order distance correction for non-unit implicit gradients.
    v=dist(points)
    length=np.linalg.norm(np.stack([dist(points+e)-dist(points-e) for e in np.eye(3)*.0004]),axis=0)/.0008
    u=v/length.clip(.5,1.1)/3
    assert np.isfinite(c).all() and np.isfinite(u).all()
    print(kind,len(p)//4,len(inner),flush=True)
    return [t.tensor(a,dtype=t.float32,device='cuda') for a in
            (p,d,c,points,u)],len(inner)

def objective(m,bank,mode):
    (p,d,c,points,u),ni=bank
    n=len(p)
    def pick(size,count): return t.randint(size,(count,),device='cuda')
    ix=t.cat([pick(n,1024),n+pick(n,1536),2*n+pick(ni,512),2*n+ni+pick(len(points)-2*n-ni,1024)])
    rgb,s=m(points[ix],t.cat([d[ix[:1024]],d[:3072]]))
    color=F.mse_loss(rgb[:1024],c[ix[:1024]])
    z=u[ix]
    tau=s.flatten()/m.net.norm_scale/64
    solid=4.605*t.sigmoid(-z/.003)
    shell=4.605/(2.506628*.009*64)*t.exp(-.5*(z/.009)**2)
    if mode=='G4':
        # Soft local opacity labels; 0.99 in deep interior.
        y=.99*t.sigmoid(-z/.003)
        geo=((1-y)*tau-y*t.log((-t.expm1(-tau)).clamp_min(1e-30))).mean()
    else:
        target={'G1':solid,'G2':shell,'G3':shell+.12*solid}[mode]
        geo=F.smooth_l1_loss(t.log1p(tau),t.log1p(target))
    return color+.1*geo

def train(tag,banks,parent=None):
    b.guard()
    dest=root/tag
    dest.mkdir(exist_ok=True)
    path=dest/'initial.pt'
    if path.exists(): return
    b.reset(206)
    a=args('newcap_v1',206)
    scenes=[b.Scene(a,b.dataset(a,'f_'+kind),'P2') for kind in ['geometry','appearance']]
    first=scenes[0].model
    for name in ['lin0','hidden','head_density','head_color']:
        setattr(scenes[1].model.net,name,getattr(first.net,name))
    restore(scenes[1].model,snapshot(first,True))
    if parent:
        old=t.load(root/parent/'initial.pt',map_location='cpu',weights_only=True)
        restore(first,old['weights'])
        for i,scene in enumerate(scenes):
            restore(scene.model,old['grids'][i])
            scene.D.trace=dest/f'source{i}.jsonl'
    scale=.2 if parent else 1
    opt=t.optim.Adam([dict(params=[s.model.net.encoder.params for s in scenes],lr=.01*scale),
        dict(params=[v for n,v in first.named_parameters() if not first.fast(n)],lr=.001*scale)],betas=(.9,.99),eps=1e-12)
    steps=300 if parent else 3000
    log=[]
    start=b.sync()
    for k in range(steps):
        i=k%2
        scene=scenes[i]
        loss=objective(scene.model,banks[i],parent or tag)
        if parent:
            photo,frame=batch(scene,scene.D.ids['train'],k+1,False)
            loss=photo+.2*(1-k/(steps-1))*loss
        update(loss,opt)
        log.append(loss.item())
        if (k+1)%500==0: print(tag,k+1,np.mean(log[-100:]),flush=True)
    elapsed=b.sync()-start
    b.checkpoint(path,dict(weights=snapshot(first,False),grids=[snapshot(s.model,True) for s in scenes],
                           seconds=elapsed+(old['seconds'] if parent else 0.),parent=parent))
    b.write(dest/'cost.json',dict(stage_seconds=elapsed,steps=steps,parent=parent,loss=log))
    print(tag,elapsed,flush=True)

def adapt(tag,target,evaluate=False):
    b.guard()
    folder=root/f'{target}-{tag}'
    folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists(): return
    a=args(target,206)
    a.kind='P2'
    D=b.dataset(a,target)
    D.trace=folder/'frames.jsonl'
    b.reset(206)
    scene=b.Scene(a,D,'P2')
    init=t.load(root/tag/'initial.pt',map_location='cpu',weights_only=True)
    if not (folder/'weights.pt').exists():
        b.adapt(scene,a,folder,'S0',init)
    if evaluate:
        restore(scene.model,t.load(folder/'weights.pt',map_location='cpu',weights_only=True))
        rec=dict(id='track_g1_'+folder.name,variant=tag,target=target,settings=vars(a),
                 pre_seconds=init['seconds'],**b.records(D))
        b.score.evaluate(D,scene,rec)
        assert [v['index'] for v in rec['views']]==D.ids['test']
        b.write(folder/'result.json',rec)

if __name__=='__main__':
    lock=b.acquire()
    root.mkdir(exist_ok=True)
    b.INTERVAL=500
    start=b.sync()
    banks=[pool(kind) for kind in ['geometry','appearance']]
    if not (root/'pool.json').exists(): b.write(root/'pool.json',dict(seconds=b.sync()-start))
    for tag in direct: train(tag,banks)
    for target in targets:
        for tag in direct: adapt(tag,target)
    scores={tag:float(np.mean([v['val'] for target in targets for v in
        json.loads((root/f'{target}-{tag}'/'history.json').read_text()) if v['step'] in (300,1000,3000)])) for tag in direct}
    winner=max(scores,key=scores.get)
    b.write(root/'selection.json',dict(scores=scores,winner=winner))
    train('G5',banks,winner)
    for target in targets:
        adapt('G5',target)
    for target in targets:
        for tag in direct+['G5']: adapt(tag,target,True)
