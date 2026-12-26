"""Run after or alongside the main F2 launcher. GPU lock serializes both."""
from run_f2 import *
from learning import batch,optim,update,restore
import csv

def probe(tag):
    a=args('newcap_v1',206)
    D=b.dataset(a,a.split)
    init=initial(tag)
    b.reset(206)
    scene=b.Scene(a,D,'P2')
    m=scene.model
    restore(m,init['weights'])
    opt=optim(m,.01,0)
    i=D.ids['train'][0]
    mask=D.image(i,'train')[1].flatten()
    ix=torch.where(mask>.5)[0]
    ix=ix[::max(1,len(ix)//256)][:256]
    o,d,n,f=scene.rays(D.C[i],ix)
    x=o+d*((n+f)/2).reshape(-1,1)
    rows=[]
    for k in range(301):
        if k in [0,10,50,100,300]:
            h=m.features(x).detach().requires_grad_()
            raw=m.net.head_density(m.hidden(h,x.new_tensor([1.,0,0]).expand_as(x)))
            rgb=m.net.head_color(m.hidden(h,d*m.axis)).sigmoid()
            jac=[torch.autograd.grad(v.sum(),h,retain_graph=True)[0] for v in [raw,*rgb.unbind(1)]]
            eig=torch.linalg.eigvalsh(torch.cov(h.detach().double().T)).clamp_min(0)
            p=eig/eig.sum().clamp_min(1e-30)
            with torch.no_grad():
                acc=scene.call(o,d,n,f,False)['acc'].mean()
                row=dict(tag=tag,step=k,opacity=float(acc),logit=float(raw.mean()),
                         derivative=float(raw.sigmoid().mean()),logit_jac=float(jac[0].norm(dim=1).mean()),
                         rgb_jac=float(torch.stack(jac[1:]).square().sum((0,2)).sqrt().mean()),
                         rank=float((-(p*p.clamp_min(1e-30).log()).sum()).exp()))
        for g in opt.param_groups: g['lr']=g['base']*.1**(k/3000)
        loss,_=batch(scene,D.ids['train'],k+1,False)
        update(loss,opt)
        if k in [0,10,50,100,300]:
            row['grid_grad']=float(m.net.encoder.params.grad.norm())
            rows.append(row)
    return rows

def report():
    rows=[]
    frames={}
    for path in sorted(root.glob('*-*-F*/result.json')):
        r=json.loads(path.read_text())
        h=json.loads((path.parent/'history.json').read_text())
        ids=[v['frame'] for v in h if v['step']]
        key=(r['target'],r['settings']['seed'])
        assert len(ids)==3000 and set(ids)<=set(r['ids']['train'])
        assert frames.setdefault(key,ids)==ids
        rows.append(dict(target=key[0],seed=key[1],variant=r['variant'],**r['metrics'],
                         seconds=r['seconds'],**{'val'+str(v['step']):v['val'] for v in h if 'val' in v}))
    if rows: save('summary',rows)

def save(name,rows):
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    if '--report' in sys.argv:
        report()
    else:
        lock=b.acquire()
        b.INTERVAL=500
        save('probe',[row for tag in ['F1','F4','F5','F6'] for row in probe(tag)])
        for seed in [206,207,208]:
            for target in ['newcap_v1','lego','hotdog']:
                for tag in ['F0','F1','F6','F2','F3','F4','F5','F7']:
                    run(tag,target,seed)
                report()
