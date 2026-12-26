"""Sequential 6000-update visual replications. Run from NeRF_Benchmark."""
from run_f2 import b,args,Path,json,torch as t
from learning import restore,optim,batch,update,snapshot
from run import Field
import math,random,sys,background,numpy as np
from PIL import Image
R=Path('experiments/showcase')
R.mkdir(exist_ok=True)
marks=[1,5,10,25,50,75,100,150,200,250,300,400,500,600,750,900,1000,1100,1250,1500,1750,2000,2250,2500,2750,3000,3250,3500,3750,4000,4250,4500,4750,5000,5250,5500,5750,6000]
def jitter_graph():
    import graph
    from utils.sh_utils import eval_sh
    render=graph.render
    def wrapped(cam,g,pipe,bg,**kw):
        if t.is_grad_enabled() and g.active_sh_degree and not kw:
            v=g.get_xyz-cam.camera_center
            az=t.atan2(v[:,1],v[:,0])
            el=(t.atan2(v[:,2],v[:,:2].norm(dim=1))+wrapped.offset).clamp(-math.pi/2,math.pi/2)
            v=t.stack([el.cos()*az.cos(),el.cos()*az.sin(),el.sin()],1)
            kw['override_color']=(eval_sh(g.active_sh_degree,g.get_features.transpose(1,2),v)+.5).clamp_min(0)
        return render(cam,g,pipe,bg,**kw)
    graph.render=wrapped
    return wrapped
def go(name,tag):
    p=R/(name+'-'+tag)
    p.mkdir(exist_ok=True)
    if (p/'result.json').exists():return
    b.guard()
    a=args(name,206);a.steps=6000;a.random_bg=not tag.endswith('white')
    native=tag.startswith('nv');gs=tag.startswith('gs'); field=tag in ['classic','hash','ku','tu','ru','nu']
    b.reset(206)
    D=b.dataset(a,name); D.trace=p/'loads.jsonl'
    if gs:
        import graph
        if tag=='gs_rows':a.row_bias=.5;a.split=name
        M=graph.Graph(a,D)
        if tag=='gs_jitter': adjust=jitter_graph()
    elif native:
        from nv import Native
        a.batch=65536
        M=Native(a,D,p)
    elif field:
        a.method=tag;a.random_bg=False;a.chunk=2048
        if tag in ['nu','tu','ru']:a.batch=256
        M=Field(a,D)
    else:
        M=b.Scene(a,D,'P2')
        if tag in ('F6','P2','G3','G5','G3T','G5T','F6T'):
            from run_f2 import fixed
            key=tag.rstrip('T')
            ck=fixed['F1' if key=='P2' else key] if key in ['P2','F6'] else Path('experiments/track_g1')/key/'initial.pt'
            restore(M.model,t.load(ck,map_location='cpu',weights_only=True)['weights'])
        opt=optim(M.model,.01,.001 if tag in ['scratch','jitter'] else 0)
    val=D.ids['val'][0]
    gt,mask=D.image(val,'val')
    def png(key,x):
        Image.fromarray((x.detach().clamp(0,1)*255).round().byte().cpu().numpy()).save(p/(key+'.png'))
    png('ref',gt)
    rec=dict(id='showcase_'+p.name,name=name,tag=tag,ids=D.ids,camera=val,history=[],frames=[],steps=a.steps,batch=a.batch,seed=1337 if native else 206,hardware=t.cuda.get_device_name())
    elapsed=0
    start=b.sync()
    for k in range(1,a.steps+1):
        if native:
            if a.random_bg:M.b.background_color=[*background.color(206,k),1.]
            M.b.train(a.batch);assert M.b.training_step==k
            loss=M.b.loss
        elif gs:
            i=random.choice(D.ids['train'])
            if tag=='gs_jitter':adjust.offset=random.Random(f'jitter:206:{k}').uniform(-math.pi/12,math.pi/12)*(-1 if D.real else 1)
            loss=M.train(i,k);rec['frames'].append(i)
        elif field:
            i=random.choice(D.ids['train']);rec['frames'].append(i);loss=M.train(i,k)
        else:
            for h in opt.param_groups:h['lr']=h['base']*.1**((k-1)/a.steps)
            if tag.endswith('T'):
                from show_tau import tau_batch
                loss,i=tau_batch(M,k)
            else:loss,i=batch(M,D.ids['train'],k,tag=='jitter')
            update(loss,opt);rec['frames'].append(i)
        if k not in marks:continue
        elapsed+=b.sync()-start
        with t.no_grad():
            rgb,op,z=M.render(D.C[val])
            png(f'{k}_rgb',rgb);png(f'{k}_alpha',op)
            png(f'{k}_error',3*(rgb-gt).abs())
            png(f'{k}_depth',t.where(op>.1,(z-D.m['near'])/(D.m['far']-D.m['near']),0.))
            row=dict(step=k,seconds=elapsed,loss=float(loss),psnr=float(-10*(rgb-gt).square().mean().log10()),iou=float(((op>.5)&(mask>.5)).sum()/((op>.5)|(mask>.5)).sum()),bg=float(op[mask==0].mean()))
            assert math.isfinite(row['loss']) and math.isfinite(row['psnr'])
            if gs:
                xyz=((M.g.get_xyz/M.s-D.mid)/(D.hi-D.lo).max()).cpu().numpy()
                hist=np.histogram2d(xyz[:,2]*(-1 if D.real else 1),xyz[:,0],bins=128,range=[[-.5,.5],[-.5,.5]],weights=M.g.get_opacity.flatten().cpu().numpy())[0]
                np.save(p/f'{k}_points.npy',hist[::-1].copy());row['points']=len(xyz)
            elif not native and not field:
                y,x=t.meshgrid(*[t.arange(128,device='cuda')]*2,indexing='ij')
                m=M.model
                pts=D.mid+t.stack([x-63.5,x*0,63.5-y],-1).float().reshape(-1,3)*m.axis/128/m.net.norm_scale
                np.save(p/f'{k}_sigma.npy',(m.sigma(pts)/m.net.norm_scale).reshape(128,128).cpu().numpy())
            rec['history'].append(row)
            b.write(p/'progress.json',rec)
            if k in (1,300,3000,6000): print(name,tag,row,flush=True)
            if k in (3000,6000):
                if native:M.b.save_snapshot(str((p/f'{k}.ingp').resolve()),False)
                else:b.checkpoint(p/f'{k}.pt',M.state()[0] if gs else (M.models.state_dict() if field else snapshot(M.model)))
        start=b.sync()
    assert set(rec['frames'])<=set(D.ids['train'])
    b.score.evaluate(D,M,rec)
    assert [v['index'] for v in rec['views']]==D.ids['test']
    b.write(p/'result.json',rec)
if __name__=='__main__':
    name,tag=sys.argv[1:]
    lock=b.acquire()
    go(name,tag)
