"""Compare two explicitly selected completed runs from experiments/track_d."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path('experiments/track_d')
def load(p):
    return json.loads(p.read_text())
def write(p,obj):
    p.write_text(json.dumps(obj,allow_nan=False,indent=2))


def geometry(record):
    cfg=record['config']
    base=Path('datasets/processed')/load(Path('datasets/splits')/(cfg['split']+'.json'))['dataset']
    meta=load(base/'meta.json')
    ids=record['ids']['test']
    poses=np.array([meta['frames'][i]['c2w'] for i in ids])
    radius=np.linalg.norm(np.subtract(meta['bounds_max'],meta['bounds_min']))
    d=poses[:,:3,3]-meta['target']
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    angles=np.degrees(np.arccos(np.clip(d@d.T,-1,1)))
    frames=[]
    for i in ids:
        with np.load(Path('results/images')/record['id']/str(i)/'geom.npz') as data:
            depth,alpha=data['depth'],data['opacity']
        h,w=depth.shape
        mask=np.asarray(Image.open(base/meta['frames'][i]['mask']).resize((w,h),Image.Resampling.LANCZOS))>127
        frames.append((depth,alpha,mask))
    fx,fy,cx,cy=[meta[k]*s for k,s in zip(['fx','fy','cx','cy'],[w/meta['width'],h/meta['height']]*2)]
    for j,(z,a,m) in enumerate(frames):
        v,u=np.where(m)
        rays=np.stack([(u+.5-cx)/fx,(v+.5-cy)/fy,np.ones(len(u))],1)
        rays/=np.linalg.norm(rays,axis=1,keepdims=True)
        x=poses[j,:3,3]+(rays@poses[j,:3,:3].T)*z[v,u,None]
        for angle in (5,15):
            k=np.argmin(np.where(np.arange(len(ids))==j,np.inf,abs(angles[j]-angle)))
            q=(x-poses[k,:3,3])@poses[k,:3,:3]
            i=np.floor(fx*q[:,0]/q[:,2]+cx).astype(int)
            b=np.floor(fy*q[:,1]/q[:,2]+cy).astype(int)
            ok=(q[:,2]>0)&(i>=0)&(b>=0)&(i<w)&(b<h)&(a[v,u]>.9)
            i,b=i.clip(0,w-1),b.clip(0,h-1)
            dep,acc,mask=frames[k]
            valid=ok&mask[b,i]&(acc[b,i]>.9)
            yield (ids[j],ids[k],angle),valid,abs(np.linalg.norm(q,axis=1)-dep[b,i])/radius


def main():
    p=argparse.ArgumentParser()
    p.add_argument('baseline')
    p.add_argument('trial')
    p.add_argument('--thresholds',nargs='+',type=float,default=[15,18,20])
    a=p.parse_args()
    refs=[load(ROOT/k/'result.json') for k in (a.baseline,a.trial)]
    assert all(refs[0][key]==refs[1][key] for key in ('archive','ids','checkpoint'))
    assert all(refs[0]['config'][k]==refs[1]['config'][k] for k in ('seed','split','steps','width'))
    pairs=[]
    for (key,v0,e0),(other,v,e) in zip(*map(geometry,refs)):
        assert key==other
        common=v0&v
        row=dict(pair=key,common=float(common.mean()))
        for label,ok,err in [('base',v0,e0),('trial',v,e)]:
            row[label]=dict(coverage=float(ok.mean()),mae=float(err[ok].mean()) if ok.any() else None,
                agreement=float((ok&(err<.02)).mean()),strict=float((ok&(err<.01)).mean()),
                matched=float((err[common]<.02).mean()) if common.any() else None)
        pairs.append(row)
    timing={}
    for rec in refs:
        hist=load(ROOT/rec['id']/'history.json')
        timing[rec['id']]={str(q):next((r['seconds'] for r in hist if 'val' in r and r['val']>=q),None)
                           for q in a.thresholds}
    write(ROOT/a.trial/('vs-'+a.baseline+'.json'),dict(timing=timing,pairs=pairs))


if __name__=='__main__':
    main()
