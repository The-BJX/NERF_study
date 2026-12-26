"""CPU-only test-to-test consistency analysis, from NeRF_Benchmark."""
from pathlib import Path
import numpy as np
import csv,json,time,sys
from PIL import Image
root=Path(__file__).resolve().parents[1]
out=Path('experiments/transfer')
out.mkdir(exist_ok=True)
def load(p):return json.loads(p.read_text())
def save(p,rows):
 with p.with_suffix('.tmp').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 p.with_suffix('.tmp').replace(p)

def measure(rec,reference=None):
 matched={}
 tag=rec['id']
 folder=Path('results/images')/tag
 ids=rec['ids']['test']
 assert [r['index'] for r in rec['views']]==ids
 split=rec['config']['split']
 base=Path('datasets/processed')/load(Path('datasets/splits')/(split+'.json'))['dataset']
 meta=load(base/'meta.json')
 C=np.array([meta['frames'][i]['c2w'] for i in ids])
 diam=np.linalg.norm(np.subtract(meta['bounds_max'],meta['bounds_min']))
 dirs=C[:,:3,3]-meta['target']
 dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
 angle=np.rad2deg(np.arccos(np.clip(dirs@dirs.T,-1,1)))
 frames=[]
 for i in ids:
  with np.load(folder/str(i)/'geom.npz') as g:
   d,a=g['depth'],g['opacity']
  h,w=d.shape
  mask=np.array(Image.open(base/meta['frames'][i]['mask']).resize((w,h),Image.Resampling.LANCZOS))>127
  frames.append((d,a,mask))
 fx,fy,cx,cy=[meta[k]*s for k,s in zip(['fx','fy','cx','cy'],[w/meta['width'],h/meta['height']]*2)]
 stats=[]
 for j,(d,a,m) in enumerate(frames):
  v,u=np.where(m)
  ray=np.stack([(u+.5-cx)/fx,(v+.5-cy)/fy,np.ones(len(v))],axis=-1)
  ray/=np.linalg.norm(ray,axis=1,keepdims=True)
  x=C[j,:3,3]+(ray@C[j,:3,:3].T)*d[v,u,None]
  for nominal in (5,15):
   k=np.argmin(np.where(np.arange(len(ids))==j,np.inf,abs(angle[j]-nominal)))
   q=(x-C[k,:3,3])@C[k,:3,:3]
   z=q[:,2]
   uu=np.floor(q[:,0]*fx/z+cx).astype(int)
   vv=np.floor(q[:,1]*fy/z+cy).astype(int)
   inside=(z>0)&(uu>=0)&(uu<w)&(vv>=0)&(vv<h)
   uu=uu.clip(0,w-1);vv=vv.clip(0,h-1)
   dep,acc,mask=frames[k]
   valid=inside & (a[v,u]>.9) & (acc[vv,uu]>.9) & mask[vv,uu]
   residual=(np.linalg.norm(q,axis=1)-dep[vv,uu])/diam
   delta=np.abs(residual)
   key=(ids[j],nominal)
   matched[key]=(valid,delta)
   if reference is not None:
    old,prev=reference[key]
    common=valid&old
    stats.append(dict(frame=ids[j],angle=nominal,common=common.mean(),coverage=valid.mean(),agreement=(valid&(delta<.02)).mean(),strict=(valid&(delta<.01)).mean(),
      delta_pp=100*((delta[common]<.02).mean()-(prev[common]<.02).mean()),
      delta_mae=100*(delta[common].mean()-prev[common].mean())))
    continue
   stats.append(dict(frame=ids[j],neighbor=ids[k],nominal=nominal,angle=angle[j,k],
    coverage=valid.mean(),agreement=(valid&(delta<.02)).mean(),
    agreement1=(valid&(delta<.01)).mean(),front=(valid&(residual<-.02)).mean(),
    behind=(valid&(residual>.02)).mean(),mae=delta[valid].mean() if valid.any() else np.nan))
 return matched if reference is None else stats

rows=[]
for split in ('newcap_v1','newcap_v2','lego_high'):
 for steps in (3000,12000):
  baseline=load(root/'overnight'/f'ce3-{split}-H-1-206-{steps}'/'result.json')
  ref=measure(baseline)
  for rec in [baseline]+[load(p) for p in sorted(out.glob(f'tracks-S*-{split}-*/result.json'))]:
   cfg=rec['config']
   if cfg['steps']!=steps:continue
   assert rec['ids']==baseline['ids'] and rec['archive']==baseline['archive']
   case=cfg.get('case','H1')
   if case=='S7':case+=cfg['filter']
   row=dict(split=split,steps=steps,case=case,id=rec['id'],**rec['metrics'])
   stats=measure(rec,ref)
   save(out/(rec['id']+'.csv'),stats)
   for angle in [5,15]:
    group=[s for s in stats if s['angle']==angle]
    for key in ['coverage','agreement','strict','common','delta_pp','delta_mae']:
     row[key+str(angle)]=np.nanmean([s[key] for s in group])
    row['wins'+str(angle)]=sum(s['delta_pp']>0 for s in group)
   if case=='H1':base=row
   for k in ['agreement5','agreement15','strict15','coverage15','fg_psnr','iou','leak','lpips']:
    row['diff_'+k]=(row[k]-base[k])*(1 if k in ['fg_psnr','lpips'] else 100)
   rows.append(row)
save(out/'trackA.csv',rows)
