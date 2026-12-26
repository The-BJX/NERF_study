"""Recheck low-visibility test points against every training camera."""
from occlusion import dest, root, acquire, json, np, t, Data, NS, Model, holdout, inspect_ray
import csv
lock=acquire()
rows=[]
for path in sorted(dest.glob("ce3*.json"),key=lambda p:('newcap_v1' not in p.name,p.name)):
    cfg=json.loads((root/path.stem/'config.json').read_text())
    D=Data(NS(**cfg['config']))
    holdout(D)
    assert cfg['ids']==D.ids
    M=Model(NS(**cfg['config']),D)
    M.models.load_state_dict(t.load(root/path.stem/'weights.pt',weights_only=True))
    M.models.eval()
    with np.load(path.with_suffix('.npz')) as saved:
        test=saved['test']
        vis=saved['best'][len(saved['hidden']):]
    low=(vis>=0)&(vis<.01)
    cases=t.tensor(test[low],device='cuda')
    best=t.tensor(vis[low],device='cuda')
    x=t.empty((len(cases),3),device='cuda')
    for i in np.unique(test[low,2]).astype(int).tolist():
        ids=cases[:,2]==i
        rays=M.rays(D.C[i],cases[ids,3].long())
        z,_,out=inspect_ray(M,rays)
        peak=z.gather(1,out['weights'].argmax(1,keepdim=True))
        x[ids]=rays[0]+rays[1]*peak
    if len(x):
        for i in D.ids['train']:
            C=D.C[i]
            uv=(x-C[:3,3])@C[:3,:3]@D.K.T
            u,v=(uv[:,:2]/uv[:,2:]).floor().long().T
            pix=(v*D.w+u).clamp(0,D.h*D.w-1)
            valid=(uv[:,2]>0)&(u>=0)&(u<D.w)&(v>=0)&(v<D.h)&(D.image(i,'train')[1].flatten()[pix]>.5)&(best<.01)
            if valid.any():
                z,T,_=inspect_ray(M,M.rays(C,pix[valid]))
                dist=(x[valid]-C[:3,3]).norm(dim=1)
                col=(z-dist[:,None]).abs().argmin(1,keepdim=True)
                best[valid]=t.maximum(best[valid],T.gather(1,col).flatten())
    err=cases[best<.01,0]
    rows.append(dict(checkpoint=path.stem,total=len(test),initial=len(x),confirmed=len(err),
                     mse=float(err.mean()) if len(err) else None,share=float(err.sum())/float(test[:,0].sum())))
    print(rows[-1],flush=True)
with (dest/'all_views.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
