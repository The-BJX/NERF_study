"""Source audit. Run from NeRF_Benchmark."""
from run_g import b,t,args,Path,json,restore,np,sdf
from density_extract import load
from common.volume import render_rays
from PIL import Image
R=Path('experiments/g_audit')
R.mkdir(exist_ok=True)
sources=['f_geometry','f_appearance']
tags=['G3','F6','G5','G1','G2','G4']
def setup(name,tag,original=False):
    p=Path('experiments/track_f/F6' if tag=='F6' else 'experiments/track_g1/'+tag)
    z=load(p/'initial.pt')
    b.reset(206)
    a=args(name,206)
    D=b.dataset(a,name)
    scene=b.Scene(a,D,'P2')
    restore(scene.model,z['weights'])
    if original:
        i=sources.index(name)
        if tag=='F6':
            assert json.loads((p/'sources.json').read_text())[i]['names']['train'][0].startswith(name+'/')
            grid=load(p/'pretrain.pt')['bank'][i]
        else: grid=z['grids'][i]
        restore(scene.model,grid)
    return scene

@t.no_grad()
def measure(scene,role,folder,n=32):
    D=scene.D
    ids=D.ids[role] if role=='test' else D.ids[role][:4]
    rows=[]
    for i in ids:
        gt,m=D.image(i,role)
        if n==32: rgb,a,_=scene.render(D.C[i])
        else:
            parts=[render_rays(scene.model,*rs,n,0,False) for rs in zip(*(r.split(131072//n) for r in scene.rays(D.C[i])))]
            rgb,a=[t.cat([p[key] for p in parts]).reshape_as(ref) for key,ref in [('rgb',gt),('acc',m)]]
        mask=m>.5
        err=(rgb-gt).square()
        rows.append(t.stack([((a>.5)&mask).sum()/((a>.5)|mask).sum(),a[m==0].mean(),a[m==1].mean(),
                            -10*err.mean().log10(),-10*err[mask].mean().log10(),a[~mask].mean()]))
        if i==ids[0]:
            canvas=t.cat([gt,m[...,None].expand_as(gt),rgb,a[...,None].expand_as(gt)],1)
            Image.fromarray((canvas.clamp(0,1)*255).round().byte().cpu().numpy()).save(folder/f'{role}{n}.png')
    vals=t.stack(rows)
    assert t.isfinite(vals).all()
    return dict(ids=ids,views=vals.tolist(),**dict(zip(['iou','bg','fg','psnr','fgpsnr','leak'],vals.mean(0).tolist())))

def alignment(D,name):
    # Recast four subpixels using loaded training-camera intrinsics and poses.
    errors=[]
    for i in D.ids['test']:
        K=D.K.cpu().numpy()
        C=D.C[i].cpu().numpy()
        y,x=np.indices((256,256),dtype='f').reshape(2,-1)
        d=np.stack([((x+.5)/2-K[0,2])/K[0,0],((y+.5)/2-K[1,2])/K[1,1],np.ones_like(x)],1)@C[:3,:3].T
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        depth=np.full(len(d),2.7,dtype='f')
        active=np.arange(len(d))
        hit=np.zeros(len(d),bool)
        for k in range(330):
            if not len(active): break
            s=sdf(C[:3,3]+d[active]*depth[active,None],name[2:])
            depth[active]+=s
            hit[active[s<.00025]]=True
            active=active[(s>=.00025)&(depth[active]<5.25)]
            if k==109: early=hit.copy()
        mask=D.image(i,'test')[1].cpu().numpy()
        def diff(h): return int(np.sum(np.round(255*h.reshape(128,2,128,2).mean((1,3)))!=np.round(mask*255)))
        errors.append([i,diff(early if k>=109 else hit),diff(hit),len(active)])
    return errors
if __name__=='__main__':
    lock=b.acquire()
    for name in sources:
        for tag in tags:
            f=R/f'{name}-{tag}-original'
            f.mkdir(exist_ok=True)
            scene=setup(name,tag,True)
            if tag=='G3': b.write(R/(name+'_alignment.json'),alignment(scene.D,name))
            for n in [32,128,256]:
                path=f/f'{n}.json'
                if path.exists(): continue
                r=measure(scene,'test',f,n)
                b.write(path,r)
                print(name,tag,n,round(r['iou'],4),round(r['bg'],4),flush=True)
