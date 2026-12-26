"""Post-fit training-only diagnostics. No optimizer updates."""
import copy
import torch as t
from torch.nn import functional as F
from support import rotate,elevation,Support
from learning import restore


def inspect(scene):
    D,m=scene.D,scene.model
    original=copy.deepcopy(m)
    restore(original,scene.anchor)
    xs,ds=[],[]
    cameras=D.ids['train'][::max(1,len(D.ids['train'])//8)][:8]
    for i in cameras:
        gt,mask=D.image(i,'train')
        ids=t.where(mask.flatten()>.5)[0][::11][:64]
        o,d,n,f=scene.rays(D.C[i],ids)
        with t.no_grad():
            out=scene.call(o,d,n,f,False)
            keep=out['acc'].flatten()>.8
            depth=out['depth']/out['acc'].flatten().clamp_min(.01)
            xs.append((o+d*depth[:,None])[keep])
            ds.append(d[keep])
    x=t.cat(xs)
    if len(x)==0:
        return dict(points=0)
    d=t.cat(ds)*m.axis
    h=m.features(x).detach().requires_grad_()
    support=scene.support or Support(D)
    if support.volume is None:
        support.refresh(scene)

    def query(v):
        gate=.25+.75*support(x,v) if scene.c=='R6-gated' else None
        g,l,gr,lr,_=scene.adapter.correct(m,h,v,None,scene.a.strength,gate)
        return t.cat([gr,lr],1),lr-l

    g0=original.net.head_density(original.hidden(h,h.new_tensor([1.,0.,0.]).expand_as(d)))
    l0=original.net.head_color(original.hidden(h,d))
    base=t.cat([g0,l0],1)
    pred,correction=query(d)
    def jac(y):
        return t.stack([t.autograd.grad(col.sum(),h,retain_graph=True)[0] for col in y.T],1)
    j0,j=jac(base),jac(pred)
    stats=dict(points=len(x),jacobian_relative=float((j-j0).norm()/j0.norm().clamp_min(1e-8)),
        jacobian_cosine=float(F.cosine_similarity(j.flatten(),j0.flatten(),dim=0)),
        decoder_logit_rms=float((pred-base).square().mean().sqrt()),
        density_drift=float((pred[:,0]-g0.flatten()).abs().mean()))
    if scene.a.grid_reference:
        from pathlib import Path
        import json
        folder=Path('experiments/track_d')/scene.a.grid_reference
        rec=json.loads((folder/'config.json').read_text())
        assert rec['ids']==D.ids and rec['archive']==D.m['sha256'] and rec['config']['case']=='P2'
        assert all(rec['config'][k]==getattr(scene.a,k) for k in ('steps','split','seed','width'))
        z=t.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        assert z['k']==scene.a.steps
        with t.no_grad():
            original.load_state_dict(z['model'])
            features=original.features(x)
            gg=original.net.head_density(original.hidden(features,h.new_tensor([1.,0.,0.]).expand_as(d)))
            cc=original.net.head_color(original.hidden(features,d))
            stats['grid_logit_rms']=float((t.cat([gg,cc],1)-base).square().mean().sqrt())
            stats['reference']=scene.a.grid_reference
    with t.no_grad():
        views=[query(rotate(d,k*t.pi/180)) for k in range(-30,31,5)]
        sweep=t.stack([v for v,_ in views])
        stats.update(rgb_sd=float(sweep[:,:,1:].sigmoid().std(0).mean()),
            residual_sd=float(t.stack([r for _,r in views]).std(0).mean()),
            density_range=float((sweep[:,:,0].amax(0)-sweep[:,:,0].amin(0)).max()))
        confidence=support(x,d).flatten()
        stats['coverage_bins']=[]
        for lo in [0.,.25,.5,.75]:
            mask=(confidence>=lo)&(confidence<(lo+.25 if lo<.75 else 1.01))
            stats['coverage_bins'].append(dict(lower=lo,n=int(mask.sum()),
                correction=float(correction[mask].norm(dim=1).mean()) if mask.any() else None))
    # Chain-rule decomposition of actual image gradients through both branches.
    if m.net.encoder.params.requires_grad:
        i=cameras[0]
        gt,mask=D.image(i,'train')
        ids=t.where(mask.flatten()>.5)[0][::5][:128]
        scene.offset=0.
        out=scene.call(*scene.rays(D.C[i],ids),True)
        loss=(out['rgb']-gt.reshape(-1,3)[ids]).square().mean()+.1*(
            out['acc'].flatten()-mask.flatten()[ids]).square().mean()
        _,_,_,_,_,g,l,_=scene.last
        dg,dl=t.autograd.grad(loss,(g,l),retain_graph=True)
        def path(y,dy,w):
            return t.autograd.grad(y,w,grad_outputs=dy,retain_graph=True)[0].flatten()
        for name,w in [('grid',m.net.encoder.params),('shared',next(scene.adapter.shared.parameters())
                       if hasattr(scene.adapter,'shared') else None)]:
            if w is None:
                continue
            a,b=path(g,dg,w),path(l,dl,w)
            stats[name]=dict(geometry=float(a.norm()),appearance=float(b.norm()),
                cosine=float(F.cosine_similarity(a,b,dim=0)) if a.norm()*b.norm()>0 else None)
    return stats
