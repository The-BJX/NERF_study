"""Sequential frozen-decoder diagnostics. Re-run to skip completed cells."""
from g_source import *
from run_g import objective,pool
from learning import optim,update,snapshot
from common.volume import sample_stratified,sample_pdf,integrate
import background,random,hashlib
steps=[0,10,50,100,300,1000,2000,3000]
controls=['G3','F6','G5']
targets=['newcap_v1','lego']
def jobs():
    for name in sources:
        for tag in tags: yield name,tag,'mse'
        yield name,'G3','direct'
    for name in sources+targets:
        for tag in controls:
            if name in targets: yield name,tag,'mse'
            yield name,tag,'tau'

def fit(name,tag,mode):
    folder=R/f'{name}-{tag}-{mode}'
    folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists():return
    b.guard()
    bank=pool(name[2:]) if mode=='direct' else None
    scene=setup(name,tag)
    D,m=scene.D,scene.model
    opt=optim(m,.01,0)
    param=m.net.encoder.params
    assert all(not p.requires_grad for n,p in m.named_parameters() if not m.fast(n))
    checksum=lambda v:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
    grid=checksum(param)
    frames=[];history=[]; samples=[]; reliables={}
    def val(k,stats):
        row=dict(step=k,**measure(scene,'val',folder),**stats)
        history.append(row)
        (folder/'val32.png').replace(folder/f'v{k}.png')
        b.write(folder/'curve.json',history)
        if k in (0,300,3000):print(folder.name,k,round(row['iou'],3),round(row['bg'],4),round(row['psnr'],2),flush=True)
    val(0,{})
    for k in range(1,3001):
        opt.param_groups[0]['lr']=.01*.1**((k-1)/3000)
        stats={}
        if bank:
            loss=objective(m,bank,'G3')
        else:
            i=random.choice(D.ids['train'])
            frames.append(i)
            gt,mask=D.image(i,'train')
            if i not in reliables:
                reliables[i]=(t.nn.functional.max_pool2d(mask[None,None],3,1,1).flatten()==0)
            fg=t.where(mask.flatten()>.5)[0]
            ix=t.cat([fg[t.randint(len(fg),(256,),device='cuda')],t.randint(D.w*D.h,(256,),device='cuda')])
            samples.append(ix)
            bg=gt.new_tensor(background.color(206,k))
            a=mask.flatten()[ix]
            target=background.compose(gt.reshape(-1,3)[ix],a,bg)
            o,d,n,f=scene.rays(D.C[i],ix)
            with t.no_grad():
                tc=sample_stratified(n,f,32,True)
                coarse=integrate(m,o,d,tc,bg,0.)
                mid=.5*(tc[:,1:]+tc[:,:-1])
                ts=t.cat([tc,sample_pdf(mid,coarse['weights'][:,:-1],16)],1).sort(1).values
            def field(x,v):
                nonlocal sigma
                rgb,sigma=m(x,v)
                return rgb,sigma
            sigma=None
            out=integrate(field,o,d,ts,bg,0.)
            tau=(sigma.reshape_as(ts)[:,:-1]*ts.diff()).sum(1)
            safe=reliables[i][ix]
            penalty=(out['acc'].flatten()-a).square()
            if mode=='tau': penalty=t.where(safe,tau,penalty)
            loss=(out['rgb']-target).square().mean()+.1*penalty.mean()
            if k in steps or k==1:
                isolated=.1*(penalty*safe).mean()
                stats=dict(bg_grad=float(t.autograd.grad(isolated,param,retain_graph=True)[0].norm()),
                           thickness=float(tau[safe].mean()),n_bg=int(safe.sum()))
        update(loss,opt)
        if k in steps or k==1:
            stats.update(grad=float(param.grad.norm()),loss=float(loss.detach()))
            if k==1:history[0].update(stats)
            else:val(k,stats)
    assert set(frames)<=set(D.ids['train'])
    b.checkpoint(folder/'grid.pt',snapshot(m,True))
    test=measure(scene,'test',folder)
    b.write(folder/'result.json',dict(name=name,tag=tag,mode=mode,grid=grid,frames=frames,
           pixels=checksum(t.stack(samples)) if samples else None,history=history,test=test))
if __name__=='__main__':
    lock=b.acquire()
    for job in jobs(): fit(*job)
