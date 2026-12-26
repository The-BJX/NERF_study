from night import (root, ROOT, Data, Model, holdout, query, render_rays, background,
                   rotate, elevation, t, np, NS, json, random, acquire)
import sys, hashlib
from unittest.mock import patch

dest = ROOT/'occlusion_phase1'
dest.mkdir(exist_ok=True)
integrate = render_rays.__globals__['integrate']

def inspect_ray(M, rays, step=None, gt=None, mask=None):
    o,d,n,f = rays
    cache = {}
    def record(*args, **kwargs):
        cache['z'] = args[3]
        return integrate(*args, **kwargs)
    def field(x,v):
        if step and M.a.variant=='H':
            offset=random.Random(f'jitter:{M.a.seed}:{step}').uniform(-np.pi/12,np.pi/12)
            v=rotate(v,(elevation(v,1)+offset).clamp(-np.pi/2,np.pi/2),1)
        with t.no_grad():
            c,s=query(M.models[0],x,v,M.a.variant)
        cache['c'],cache['s']=c.requires_grad_(bool(step)),s.requires_grad_(bool(step))
        return c,s
    bg=o.new_tensor(background.color(M.a.seed,step) if step else [1.]*3)
    with patch.dict(render_rays.__globals__, integrate=record):
        out=render_rays(field,o,d,n,f,32,16,bool(step),bg=bg)
    z=cache['z']
    dx=z.diff(append=z[:,-1:])
    alpha=1-(-cache['s'].detach().reshape_as(z)*dx).exp()
    T=t.cat([t.ones_like(z[:,:1]),1-alpha+1e-10],1).cumprod(1)[:,:-1]
    assert t.allclose(T*alpha,out['weights'])
    if step:
        residual=out['rgb']-background.compose(gt,mask,bg)
        loss=(residual.square().mean(1)+.1*(out['acc'].flatten()-mask).square()).sum()
        c,s=t.autograd.grad(loss,(cache['c'],cache['s']))
        gc=c.reshape(*z.shape,3).norm(dim=2)
        gs=s.reshape_as(z).abs()
        assert t.allclose(gc,2/3*residual.detach().norm(dim=1)[:,None]*T*alpha,atol=1e-7)
        assert t.isfinite(gs).all()
        return z,dx,T,alpha,gc,gs
    return z,T,out

def pick(ids,count):
    return random.Random(713).sample(ids,min(count,len(ids)))

def run(split,seed,steps,variant='H'):
    src=root/f'ce3-{split}-{variant}-1-{seed}-{steps}'
    path=dest/(src.name+'.json')
    if path.exists(): return
    cfg=json.loads((src/'config.json').read_text())
    a=NS(**cfg['config'])
    t.manual_seed(1234)
    D=Data(a)
    holdout(D)
    assert D.ids==cfg['ids'] and D.m['sha256']==cfg['archive']
    M=Model(a,D)
    M.models.load_state_dict(t.load(src/'weights.pt',weights_only=True))
    M.models.eval()
    train=D.ids['train']
    refs=pick(train,16)
    rows=[]
    hidden=[]
    for k,i in enumerate(train):
        gt,mask=D.image(i,'train')
        mask=mask.flatten()
        fg=t.where(mask>.5)[0]
        ix=t.cat([fg[t.randint(len(fg),(256,),device='cuda')],t.randint(len(mask),(256,),device='cuda')])
        rays=M.rays(D.C[i],ix)
        z,dx,T,alpha,gc,gs=inspect_ray(M,rays,steps-k,gt.reshape(-1,3)[ix],mask[ix])
        valid=dx>0
        isfg=(mask[ix]>.5)[:,None].expand_as(z)
        rows.append(t.stack([isfg,T,alpha,gc,gs,dx],2)[valid])
        # Uniform interval subsample of substantially occupied hidden samples.
        u,v=t.where(valid & isfg & (T<.01) & (alpha>.01))
        ids=t.randperm(len(u),device='cuda')[:32]
        u,v=u[ids],v[ids]
        hidden.append(t.cat([rays[0][u]+z[u,v,None]*rays[1][u],
                             t.full_like(z[u,v,None],i),gc[u,v,None],gs[u,v,None]],1))
    data=t.cat(rows).cpu().numpy()
    groups={}
    for label,flag in [('fg',1),('bg',0)]:
        sub=data[data[:,0]==flag]
        for suffix,arr in [('',sub),('_occupied',sub[sub[:,2]>.01])]:
            tr=arr[:,1]
            stats={'n':len(arr),'fractions':[float((tr<x).mean()) for x in (.1,.01,.001)] if len(arr) else []}
            for b,sel in [('visible',tr>=.5),('partial',(tr>=.1)&(tr<.5)),('dim',(tr>=.01)&(tr<.1)),('hidden',tr<.01)]:
                q=arr[sel]
                stats[b]=[len(q)]+(q[:,2:].mean(0).tolist() if len(q) else [])
            groups[label+suffix]=stats
    h=t.cat(hidden)
    points=[h[:,:3]]
    test=[]
    for i in D.ids['test']:
        gt,m=D.image(i,'test')
        ix=t.where(m.flatten()>.5)[0]
        ix=ix[t.randperm(len(ix),device='cuda')[:256]]
        rays=M.rays(D.C[i],ix)
        z,T,out=inspect_ray(M,rays)
        if not test:
            assert t.allclose(out['rgb'],M.call(*rays,False)['rgb'])
        w=out['weights']
        avg=out['depth']/out['acc'].flatten().clamp_min(1e-7)
        var=((z-avg[:,None]).square()*w).sum(1)/out['acc'].flatten().clamp_min(1e-7)
        peak=z.gather(1,w.argmax(1,keepdim=True))
        err=(out['rgb']-gt.reshape(-1,3)[ix]).square().mean(1)
        keep=out['acc'].flatten()>.9
        points.append((rays[0]+rays[1]*peak)[keep])
        test.append(t.stack([err,var,ix*0+i,ix,m.flatten()[ix]],1)[keep])
    x=t.cat(points)
    test=t.cat(test)
    best=x.new_full((len(x),),-1)
    support=t.zeros_like(best)
    alt=t.zeros_like(h[:,4:])
    for k,i in enumerate(refs):
        C=D.C[i]
        cam=(x-C[:3,3])@C[:3,:3]
        uv=cam@D.K.T
        u,v=(uv[:,:2]/uv[:,2:]).floor().long().T
        ok=(cam[:,2]>0)&(u>=0)&(v>=0)&(u<D.w)&(v<D.h)
        ok[:len(h)] &= h[:,3]!=i
        gt,m=D.image(i,'train')
        ix=(v*D.w+u).clamp(0,D.w*D.h-1)
        ok &= m.flatten()[ix]>.5
        ids=t.where(ok)[0]
        unique,inv=ix[ids].unique(return_inverse=True)
        for j in range(0,len(unique),2048):
            sel=(inv>=j)&(inv<j+2048)
            aidx=ids[sel]
            pix=unique[j:j+2048]
            r=M.rays(C,pix)
            z,T,out=inspect_ray(M,r)
            dist=(x[aidx]-C[:3,3]).norm(dim=1)
            row=inv[sel]-j
            col=(z[row]-dist[:,None]).abs().argmin(1)
            vis=T[row,col]
            best[aidx]=t.maximum(best[aidx],vis)
            # Surface support within two percent of scene diameter.
            close=(z[row]-dist[:,None]).abs()<.04*D.rad
            mass=(out['weights'][row]*close).sum(1)
            support[aidx]+=((mass>.25)&(vis>.1)).float()
            hidden_sel=(aidx<len(h))&(vis>.5)&(mass>.25)
            if hidden_sel.any():
                zz,_,_,_,cc,ss=inspect_ray(M,r,steps-k,gt.reshape(-1,3)[pix],m.flatten()[pix])
                b=aidx[hidden_sel]
                rr=row[hidden_sel]
                near=(zz[rr]-dist[hidden_sel,None]).abs()<.04*D.rad
                g=t.stack([(cc[rr]*near).amax(1),(ss[rr]*near).amax(1)],1)
                alt[b]=t.maximum(alt[b],g)
    n=len(h)
    recovered=(alt>0).all(1)
    def summary(sel):
        q=test[sel]
        return [len(q),float(q[:,0].mean()),float(q[:,1].mean()/((2*D.rad)**2))] if len(q) else [0]
    vis=best[n:]
    metrics=dict(groups=groups,hidden=n,visible_elsewhere=int((best[:n]>.5).sum()),
                 recovered=int(recovered.sum()),test=summary(vis>=-1),
                 obstructed=summary((vis>=0)&(vis<.01)),exposed=summary(vis>.5),
                 supported=summary(support[n:]>=2),unsupported=summary(support[n:]==0))
    np.savez_compressed(path.with_suffix('.npz'),test=test.cpu().numpy(),best=best.cpu().numpy(),
                        support=support.cpu().numpy(),hidden=h.cpu().numpy(),alt=alt.cpu().numpy())
    path.write_text(json.dumps(dict(metrics=metrics,refs=refs,ids=D.ids,
        checkpoint=hashlib.sha256((src/'weights.pt').read_bytes()).hexdigest()),indent=2))
    print(src.name,{k:v for k,v in metrics.items() if k!='groups'},flush=True)

if __name__=='__main__':
    lock=acquire()
    for split in sys.argv[1:]:
        for seed,steps in [(206,3000),(207,3000),(208,3000),(206,12000)]:
            run(split,seed,steps)
