"""Reprojection at two angular separations using camera-axis z for both implementations."""
from pathlib import Path as P
import numpy as np,json,csv
from PIL import Image
R=P('experiments/native_port')
def data(f):return json.loads(f.read_text())
def write(f,items):
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=items[0]);w.writeheader();w.writerows(items)
def records():
    for name in ['newcap_v1','lego']:
        for k in ['gs_white','gs_random','gs_jitter','gs_rows']:
            p=P('experiments/showcase')/(name+'-'+k)
            if (p/'result.json').exists():yield p,data(p/'result.json')
        for f in sorted(R.glob(name+'-*/result.json')):yield f.parent,data(f)
def meta(name):
    dataset=data(P('datasets/splits')/(name+'.json'))['dataset']
    base=P('datasets/processed')/dataset
    return base,data(base/'meta.json')
def measure(r):
    ids=r['ids']['test']
    assert [v['index'] for v in r['views']]==ids
    base,m=meta(r['name'])
    cams=np.array([m['frames'][i]['c2w'] for i in ids])
    dia=np.linalg.norm(np.subtract(m['bounds_max'],m['bounds_min']))
    dirs=cams[:,:3,3]-m['target']
    dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
    angles=np.rad2deg(np.arccos(np.clip(dirs@dirs.T,-1,1)))
    frames=[]
    for i in ids:
        with np.load(P('results/images')/r['id']/str(i)/'geom.npz') as g:
            z,op=g['depth'],g['opacity']
        h,w=z.shape
        mask=np.asarray(Image.open(base/m['frames'][i]['mask']).resize((w,h),Image.Resampling.LANCZOS))>127
        frames.append((z,op,mask))
    fx,fy,cx,cy=[m[k]*s for k,s in zip(['fx','fy','cx','cy'],[w/m['width'],h/m['height']]*2)]
    out=[]
    for j,(z,op,mask) in enumerate(frames):
        v,u=np.where(mask)
        ray=np.stack([(u+.5-cx)/fx,(v+.5-cy)/fy,np.ones(len(v))],axis=-1)
        X=cams[j,:3,3]+(ray@cams[j,:3,:3].T)*z[v,u,None]
        for deg in (5,15):
            k=np.argmin(np.where(np.arange(len(ids))==j,np.inf,abs(angles[j]-deg)))
            q=(X-cams[k,:3,3])@cams[k,:3,:3]
            d=q[:,2];safe=np.maximum(d,1e-6)
            a=np.floor(q[:,0]*fx/safe+cx).astype(int)
            b=np.floor(q[:,1]*fy/safe+cy).astype(int)
            valid=(d>0)&(a>=0)&(a<w)&(b>=0)&(b<h)&(op[v,u]>.9)&(z[v,u]>0)
            a=a.clip(0,w-1);b=b.clip(0,h-1)
            zz,oo,mm=frames[k]
            valid&=mm[b,a]&(oo[b,a]>.9)&(zz[b,a]>0)
            err=np.abs(d-zz[b,a])/dia
            out.append(dict(camera=ids[j],neighbor=ids[k],nominal=deg,angle=angles[j,k],coverage=valid.mean(),agreement=(valid&(err<.02)).mean(),strict=(valid&(err<.01)).mean()))
    return out
def process():
    dest=R/'geometry';dest.mkdir(exist_ok=True)
    total=[];views=[];history=[]
    for p,r in records():
        scene,tag=r['name'],r['tag']
        f=dest/(p.name+'.csv')
        if not f.exists():write(f,measure(r))
        with f.open() as h:vals=list(csv.DictReader(h))
        geo={k+str(n):np.mean([float(v[k]) for v in vals if int(v['nominal'])==n]) for n in [5,15] for k in ['angle','coverage','agreement','strict']}
        pre=r.get('source') if not tag.startswith('gs') else None
        info=dict(scene=scene,tag=tag)
        total.append(dict(**info,backend='Graphdeco' if tag.startswith('gs') else 'NVIDIA non-fused training',updates=r['steps'],test_views=len(r['views']),seconds=r['history'][-1]['seconds'],pre_seconds=data(P(pre).parents[1]/'result.json')['seconds'] if pre else 0,**r['metrics'],**geo))
        views.extend([info|v for v in r['views']])
        history.extend([info|dict(points='')|v for v in r['history']])
    write(R/'results.csv',total);write(R/'views.csv',views);write(R/'history.csv',history)
    print('runs',len(total),'views',len(views))
    return total
if __name__=='__main__':process()
