"""Graphdeco mask and projected transmission controls. No volumetric sigma assumption."""
from show_train import b,args,t,marks,random,math,np,jitter_graph,background,Path
import graph
from graph import ssim
from torch.nn import functional as F
import sys
R=Path('experiments/native_port')
def run(name,tag):
    b.guard()
    p=R/(name+'-'+tag)
    if (p/'result.json').exists():return
    p.mkdir(exist_ok=True,parents=True)
    a=args(name,206);a.steps=6000;a.random_bg=True
    b.reset(206)
    D=b.dataset(a,name);D.trace=p/'loads.jsonl'
    M=graph.Graph(a,D);g=M.g
    jitter='jitter' in tag
    if jitter:adjust=jitter_graph()
    v=D.ids['val'][0]
    gt,mask=D.image(v,'val')
    def png(s,x):b.score.png(p/(s+'.png'),x.detach().cpu().numpy())
    png('ref',gt)
    rec=dict(id='port_'+p.name,name=name,tag=tag,ids=D.ids,camera=v,history=[],frames=[],steps=6000,seed=206)
    elapsed=0;start=b.sync()
    for k in range(1,6001):
        i=random.choice(D.ids['train']);rec['frames'].append(i)
        if jitter:adjust.offset=random.Random(f'jitter:206:{k}').uniform(-math.pi/12,math.pi/12)*(-1 if D.real else 1)
        g.update_learning_rate(k)
        if k%1000==0:g.oneupSHdegree()
        ref,alpha=D.image(i,'train')
        bg=ref.new_tensor(background.color(206,k))
        ref=background.compose(ref,alpha,bg).permute(2,0,1)
        cam=M.camera(D.C[i])
        y=graph.render(cam,g,M.pipe,bg)
        loss=.8*(y['render']-ref).abs().mean()+.2*(1-ssim(y['render'],ref))
        # All-ones splat colors and black background give the composited coverage.
        cov=graph.render(cam,g,M.pipe,M.bg*0,override_color=t.ones_like(g.get_xyz))['render'][0]
        penalty=(cov-alpha).square()
        safe=F.max_pool2d(alpha[None,None],3,1,1)[0,0]==0
        if 'log' in tag:
            penalty=t.where(safe,-t.log((1-cov).clamp_min(1e-5)),penalty)
        if 'free' in tag:
            penalty=t.where(safe,-t.log((1-cov).clamp_min(1e-5)),t.zeros_like(cov))
        loss=loss+.1*penalty.mean()
        loss.backward()
        with t.no_grad():
            if k<4800:
                vis=y['visibility_filter'];r=y['radii']
                g.max_radii2D[vis]=t.maximum(g.max_radii2D[vis],r[vis])
                g.add_densification_stats(y['viewspace_points'],vis)
                if k>500 and k%100==0 and len(r)<100000:
                    g.densify_and_prune(.0002,.005,M.extent,20 if k>3000 else None,r)
                if k in [500,3000]:g.reset_opacity()
            g.optimizer.step();g.optimizer.zero_grad(set_to_none=True)
            if k not in marks:continue
            elapsed+=b.sync()-start
            rgb,op,z=M.render(D.C[v])
            for suffix,x in [('rgb',rgb),('alpha',op),('error',3*abs(rgb-gt)),('depth',t.where(op>.1,(z-D.m['near'])/(D.m['far']-D.m['near']),0.))]:png(f'{k}_{suffix}',x)
            row=dict(step=k,seconds=elapsed,loss=float(loss),psnr=float(-10*(rgb-gt).square().mean().log10()),iou=float(((op>.5)&(mask>.5)).sum()/((op>.5)|(mask>.5)).sum()),bg=float(op[mask==0].mean()),points=len(g.get_xyz))
            assert all(math.isfinite(x) for x in row.values())
            rec['history'].append(row);b.write(p/'progress.json',rec)
            if k in (3000,6000):b.checkpoint(p/f'{k}.pt',M.state()[0])
            start=b.sync()
    rec['seconds']=elapsed
    b.score.evaluate(D,M,rec)
    assert [v['index'] for v in rec['views']]==D.ids['test']
    b.write(p/'result.json',rec)
if __name__=='__main__':
    job=sys.argv[1:]
    if not job:
        from native_queue import run as launch
        for tag in ['gs_mask','gs_log','gs_mask_jitter','gs_log_jitter','gs_free']:
            for scene in ['newcap_v1','lego']:launch([scene,tag],'native_graph')
    else:
        lock=b.acquire()
        run(*job)
