"""Known-geometry supervision on the native, separate source grids with a shared native decoder."""
import os
os.environ['PORT_BUILD']='native_direct'
from native_lab import *
from run_g import pool
import torch.nn.functional as F
tags=['solid','shell','hybrid','occupancy','calibrated']
for tag in tags:seeds[tag]=seeds['F6']
def query(B,u,infer=False):
    inp=u.float().contiguous().cpu().numpy().tobytes()
    raw=np.frombuffer(B.lab_field(inp,b'',infer),dtype=np.float16).reshape(4096,-1).copy()
    return t.from_numpy(raw).cuda().float(),inp
def coords(m,x,d):
    q=(x*m.scale+x.new_tensor(m.offset))[:,[1,2,0]]
    assert q.min()>-1e-4 and q.max()<1.0001
    return t.cat([q,t.zeros_like(q[:,:1]),(d[:,[1,2,0]]+1)*.5],1)
def update(m,bank,tag):
    (p,d,c,points,u),ni=bank
    n=len(p)
    def pick(size,count):return t.randint(size,(count,),device='cuda')
    ix=t.cat([pick(n,1024),n+pick(n,1536),2*n+pick(ni,512),2*n+ni+pick(len(points)-2*n-ni,1024)])
    directions=t.cat([d[ix[:1024]],d[:3072]])
    B=m.b
    raw,inp=query(B,coords(m,points[ix],directions))
    raw.requires_grad_()
    rgb=raw[:1024,:3].sigmoid()
    color=F.mse_loss(rgb,c[ix[:1024]])
    z=u[ix];tau=raw[:,3].clamp(-15,15).exp()/64
    solid=4.605*t.sigmoid(-z/.003)
    shell=4.605/(2.506628*.009*64)*t.exp(-.5*(z/.009)**2)
    if tag=='occupancy':
        y=.99*t.sigmoid(-z/.003)
        geo=((1-y)*tau-y*t.log((-t.expm1(-tau)).clamp_min(1e-30))).mean()
    else:
        target={'solid':solid,'shell':shell,'hybrid':shell+.12*solid}[tag]
        geo=F.smooth_l1_loss(t.log1p(tau),t.log1p(target))
    loss=color+.1*geo
    dy=t.autograd.grad(loss*B.lab_scale(),raw)[0].half()
    assert t.isfinite(dy).all() and t.isfinite(loss)
    B.lab_field(inp,dy.cpu().numpy().tobytes(),False)
    return loss.item()
def section(m,path,k):
    y,x=t.meshgrid(*[t.arange(64,device='cuda')]*2,indexing='ij')
    u=t.stack([x-31.5,x*0,31.5-y],-1).float().reshape(-1,3)/64/m.scale+m.D.mid
    d=t.zeros_like(u);d[:,1]=1
    raw,_=query(m.b,coords(m,u,d),True)
    sigma=raw[:,3].clamp(-15,15).exp().reshape(64,64)
    np.save(path/f'{k}_sigma.npy',sigma.cpu().numpy())
    b.score.png(path/f'{k}_color.png',raw[:,:3].sigmoid().reshape(64,64,3).cpu().numpy())
    return float(sigma.mean())
def pretrain(tag):
    p=R/tag
    if (p/'result.json').exists():return
    names=seeds[tag]
    ms=[setup(n,p/n,'random') for n in names]
    rec=dict(sources=names,method=tag,ids=[m.D.ids for m in ms],history=[],steps=3000)
    banks=[pool(k) for k in ['geometry','appearance']]
    b.reset(206)
    for m in ms:assert abs(m.scale-1/3)<1e-5
    start=b.sync();elapsed=0
    for k in range(1,3001):
        i=(k-1)%2;m=ms[i];other=ms[1-i]
        if k>1:m.b.lab_copy(other.b,True)
        loss=update(m,banks[i],tag)
        if k in marks:
            elapsed+=b.sync()-start
            other.b.lab_copy(m.b,True)
            sections=[section(s,p/n,k) for s,n in zip(ms,names)]
            rec['history'].append(dict(step=k,seconds=elapsed,loss=loss,mean=sections))
            if k in (1,100,1000,3000):print(tag,rec['history'][-1],flush=True)
            start=b.sync()
    def save(q):
        for n,s in zip(names,ms):s.b.save_snapshot(str((q/n/'3000.ingp').resolve()),False)
        rec.update(seconds=elapsed,decoder=block(m.b,1),grids=[block(s.b,2) for s in ms])
        assert len(set(rec['grids']))==2
        b.write(q/'result.json',rec)
    save(p)
    if tag=='hybrid':
        q=R/'calibrated'
        for n in names:(q/n).mkdir(parents=True,exist_ok=True)
        rec.update(method='calibrated',steps=3300,history=[])
        start=b.sync()
        for k in range(1,301):
            i=(k-1)%2;m=ms[i];other=ms[1-i]
            m.b.lab_copy(other.b,True)
            step(m,k,'random',(k+1)//2)
            if k in marks:
                elapsed+=b.sync()-start;other.b.lab_copy(m.b,True)
                sections=[section(s,q/n,k) for s,n in zip(ms,names)]
                rec['history'].append(dict(step=k,seconds=elapsed,loss=m.b.loss,mean=sections))
                start=b.sync()
        save(q)
if __name__=='__main__':
    job=sys.argv[1:]
    if job:
        lock=b.acquire();b.guard()
        if len(job)==1:pretrain(job[0])
        else:target(*job)
    else:
        from native_queue import run
        for tag in ['hybrid','solid','shell','occupancy']:run([tag],'native_direct')
        for tag in tags+['hybrid_mask','hybrid_tau','calibrated_mask','calibrated_tau','F6_mask','F6_tau']:
            if not (R/tag.split('_')[0]/'result.json').exists():continue
            for name in ['newcap_v1','lego']:run([name,tag],'native_direct')
