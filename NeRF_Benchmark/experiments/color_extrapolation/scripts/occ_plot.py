"""Generate paired geometry table and plot from completed jobs."""
from pathlib import Path
import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]/'occlusion_phase2'
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
data=rows(root/'comparison.csv')
cases=['atten','density','selective','color','both','dropout','explore','explore_density','auxiliary']
splits=['newcap_v1','newcap_v2','lego_high']
labels=['Attenuate','Density','Selective','Color','Both','Dropout','Explore','Explore + density','Auxiliary']
cols=[(scene,steps) for scene in splits for steps in ('3000','12000')]
paired=[]
for r in data:
 s,n,c=r['split'],r['steps'],r['case']
 if c=='H1':continue
 a=rows(root/f'ce3-{s}-H-1-206-{n}.csv')
 b=rows(root/f'occ2-{s}-{c}-206-{n}.csv')
 assert len(a)==len(b)
 for i,j in zip(a,b):
  assert all(i[k]==j[k] for k in ['frame','neighbor','nominal'])
 for angle in ['5','15']:
  delta=lambda k:np.array([float(j[k])-float(i[k]) for i,j in zip(a,b) if i['nominal']==angle])
  pair=dict(scene=s,steps=n,variant=c,angle=angle,views=len(delta('agreement')),
     wins=int(sum(delta('agreement')>0)),median_pp=100*np.median(delta('agreement')))
  for k in ['coverage','agreement','agreement1','mae','front','behind']:
   pair[k]=100*np.nanmean(delta(k))
  paired.append(pair)
with (root/'paired.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=paired[0]);w.writeheader();w.writerows(paired)
fig,axs=plt.subplots(1,3,figsize=(14,5),layout='constrained')
for ax,key,title in zip(axs,['delta_agreement5','delta_agreement15','delta_fg_psnr'],['5° agreement (pp)','15° agreement (pp)','Foreground PSNR (dB)']):
 mat=np.full((9,6),np.nan)
 for r in data:
  if r['case']!='H1':
   mat[cases.index(r['case']),cols.index((r['split'],r['steps']))]=float(r[key])*(1 if 'psnr' in key else 100)
 limit=max(.01,np.nanmax(abs(mat)))
 ax.imshow(mat,cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
 for (y,x),v in np.ndenumerate(mat):
  if np.isfinite(v):ax.text(x,y,f'{v:+.3f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>.6*limit else 'black')
 ax.set_xticks(range(6),[s+'\n'+n[:-3]+'k' for s in ['V1','V2','Lego'] for n in ('3000','12000')])
 ax.set_yticks(range(9),labels if ax==axs[0] else ['']*9)
 ax.set_title(title)
fig.suptitle('Phase Two    /    Differences from H1, seed 206    /    Blue indicates gains; scales per panel')
fig.savefig(root/'comparison.png',dpi=180)
