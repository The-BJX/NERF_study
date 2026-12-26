import json,csv,numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
def save(name,rows):
 if not rows:return
 with (root/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
tables=[];checks=[];sweeps=[];orb=[]
for run in sorted((root/'metrics').glob('*/*')):
 meta=json.loads((run/'manifest.json').read_text())
 a=meta['args'];s=a['split'];mode=a['mode'];tag=run.parent.name+'/'+run.name
 paths=sorted(run.glob('*/record.json'))
 if len(paths)!=(6*a['azimuths'] if mode=='orbit' else len(meta['ids'][mode])):continue
 records=[json.loads(p.read_text()) for p in paths]
 errors={k:max(r['errors'][k] for r in records) for k in records[0]['errors']}
 assert max(errors.values())<2e-6 and all(v==0 for k,v in errors.items() if k.startswith('shared'))
 checks.append(dict(run=tag,n=len(paths),**errors))
 print(tag,len(paths))
 for key in records[0]['metrics']:
  ms=records[0]['metrics'][key]
  row=dict(run=tag,variant=key,n=len(records))
  for k in ['change','psnr','fg_psnr','lpips','ssim','fg_mae']:
   row[k]=np.mean([r['metrics'][key][k] for r in records]) if k in ms else ''
  if mode!='orbit':
   delta=np.array([r['metrics'][key]['psnr']-r['metrics']['baseline']['psnr'] for r in records])
   row.update(delta=delta.mean(),wins=int((delta>0).sum()))
   if s=='newcap_v1':print(key,*[round(row[k],5) for k in ['psnr','delta','fg_psnr','lpips','change']],row['wins'])
  tables.append(row)
 if mode=='orbit':
  for deg in sorted(set(r['elevation'] for r in records)):
   group=[r for r in records if r['elevation']==deg]
   orb.append(dict(run=tag,deg=deg,area=np.mean([r['geometry']['area'] for r in group]),variance=np.mean([r['geometry']['variance'] for r in group if r['geometry']['variance'] is not None]),project_change=np.mean([r['metrics']['project']['change'] for r in group])))
  paths=[p for p in paths if p.parent.name.startswith('orbit_0_')]
 zs=[p.parent/'sensitivity.npz' for p in paths if (p.parent/'sensitivity.npz').exists()]
 if not zs:continue
 def collect(p):
  with np.load(p) as z:return z['rgb'],z['sigma_probe'],z['degrees']
 items=[collect(p) for p in zs]
 theta=items[0][2]
 rgb=np.concatenate([z[0] for z in items],1)
 sig=np.concatenate([z[1] for z in items],1)
 ref=np.median(meta['train_camera_elevations'])
 j=np.argmin(abs(theta-ref))
 dc=np.linalg.norm(rgb-rgb[j],axis=2)
 ds=abs(sig-sig[j])/np.maximum(sig[j],1e-6)
 grad=np.linalg.norm(np.gradient(rgb,np.radians(theta),axis=0),axis=2)
 gs=abs(np.gradient(np.log(sig.clip(1e-6)),np.radians(theta),axis=0))
 for k,deg in enumerate(theta):
  sweeps.append(dict(run=tag,angle=deg,ref=theta[j],n=sig.shape[1],rgb_l2=dc[k].mean(),sigma_relative_median=np.median(ds[k]),sigma_relative_p90=np.percentile(ds[k],90),rgb_rate=grad[k].mean(),log_sigma_rate_median=np.median(gs[k])))
 if s=='newcap_v1' and mode=='orbit':
  print('reference',ref,theta[j],sig.shape)
  fig,axes=plt.subplots(2,2,figsize=(9,6))
  for ax,y,title in zip(axes.flat,[dc.mean(1),np.median(ds,1)*100,grad.mean(1),np.median(gs,1)],['Mean RGB distance (L2)','Median absolute density change (%)','Mean RGB slope per radian','Median absolute log density slope per radian']):
   ax.plot(theta,y,color='#086878',lw=2);ax.axvline(theta[j],ls='--',color='#dc7020');ax.set_title(title,fontsize=10);ax.grid(alpha=.2);ax.set_xlabel('Direction elevation (degrees)')
  fig.suptitle('Newcap V1 | Fixed points from four training-elevation renders')
  fig.tight_layout();fig.savefig(root/'fixed_points.png',dpi=160);plt.close(fig)
  for k in [j,10,15,23,30,40]:print(theta[k],*[round(v,5) for v in (dc[k].mean(),np.median(ds[k]),np.percentile(ds[k],90),grad[k].mean(),np.median(gs[k]))])
save('isolation.csv',checks);save('summary.csv',tables);save('sweeps.csv',sweeps);save('orbits.csv',orb)
