import numpy as np,csv,json
from pathlib import Path
import matplotlib.pyplot as plt
p=Path('experiments/track_d')
d={(i['name'],int(i['n']),i['split']):i for i in csv.DictReader(open(p/'D.csv'))}
assert len(d)==195
s=['newcap_v1','newcap_v2','lego_high']
cases=list(dict.fromkeys(i for i,n,j in d if n==300))
cols=['seconds','fg_psnr','lpips','agreement15','matched15','matched5','coverage15','iou','val']
def vals(i,n):
 return np.array([[float(d[i,n,j][k] or np.nan) for k in cols] for j in s])
rows=[]
for n in [300,3000,12000]:
 base=vals('P2',n)
 print(n,base.mean(0).round(3))
 for i in cases:
  if any((i,n,j) not in d for j in s):continue
  x=vals(i,n)
  row=dict(n=n,name=i,**dict(zip(cols,x.mean(0))),**dict(zip(['delta_'+k for k in cols],(x-base).mean(0))))
  rows.append(row)
  if i in ['P2-J','R3','R7','R6','P3-M','R3-stop','R7-R']:
   print(i,*(x-base).mean(0)[:5].round(3), 'per',*(x-base)[:,1].round(2))
with open(p/'summary.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
fig,axs=plt.subplots(1,3,figsize=(12,10),layout='constrained')
for ax,k,title in zip(axs,[1,4,0],['Foreground PSNR (dB)','Matched 15° agreement (pp)','Adaptation time (s)']):
 a=np.array([(vals(i,3000)-vals('P2',3000))[:,k] for i in cases])
 limit=np.nanpercentile(abs(a),95)
 ax.imshow(a,aspect='auto',cmap='RdBu_r' if k==0 else 'RdBu',vmin=-limit,vmax=limit)
 for (y,x),v in np.ndenumerate(a):ax.text(x,y,f'{v:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>.6*limit else 'black')
 ax.set_xticks(range(3),['V1','V2','Lego']);ax.set_yticks(range(len(cases)),cases if k==1 else ['']*len(cases));ax.set_title(title)
fig.suptitle('Track D vs P2 at 3,000 steps | Blue favors variant | Frozen-grid row starts from adapted P2')
fig.savefig(p/'comparison.png',dpi=160)
