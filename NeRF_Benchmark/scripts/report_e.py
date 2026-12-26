import csv,json,numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('experiments/track_e/1000')
d={(r['mode'],r['chain']):r for f in p.glob('*/metrics.json') for r in [json.loads(f.read_text())]}
assert len(d)==45
rows=[];pairs=[]
for (m,key),r in sorted(d.items()):
 names=key.split('-')
 fg,psnr,iou=r['quality']
 row=dict(method='E'+str(m),path=key,fg=fg,psnr=psnr,iou=iou,alpha=r['alpha'],seconds=r['history'][-1]['seconds'],vs_E0=fg-d[0,key]['quality'][0],vs_E1=fg-d[1,key]['quality'][0],accepted_fg=r['matrix'][names[-1]][0])
 for x in r['history']:row['val'+str(x['step'])]=x['val']
 rows.append(row)
 for i,name in enumerate(names[:-1]):
  prev=d[m,'-'.join(names[:i+1])]
  v=r['matrix'][name][0]
  pairs.append(dict(method=m,path=key,object=name,fg=v,vs_snapshot=v-prev['quality'][0],vs_initial_shared=v-prev['matrix'][name][0]))
for filename,data in [('summary',rows),('retention',pairs)]:
 with (p/(filename+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
for m in range(5):
 a=[r for r in rows if r['method']=='E'+str(m)]
 b=[r for r in pairs if r['method']==m]
 print(m,'time,ret,ret initial,worst',np.round([np.mean([r['seconds'] for r in a]),np.mean([r['vs_snapshot'] for r in b]),np.mean([r['vs_initial_shared'] for r in b]),min(r['vs_snapshot'] for r in b)],3))
keys=[r['path'] for r in rows if r['method']=='E0' and '-' in r['path']]
fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
mat=[]
for k in keys:
 v=[d[m,k]['quality'][0] for m in range(5)]
 print(k,np.round(v,3),d[4,k]['alpha'])
 mat.append(np.array(v)-v[1])
ax.imshow(mat,cmap='RdBu',vmin=-1,vmax=1,aspect='auto')
for (i,j),v in np.ndenumerate(mat):ax.text(j,i,f'{v:+.3f}',ha='center',va='center',color='white' if abs(v)>.6 else 'black')
ax.set_yticks(range(len(keys)),keys);ax.set_xticks(range(5),['E0 Frozen','E1 Reset','E2 Inherit','E3 Replay','E4 Gated'])
ax.set_title('Target foreground PSNR relative to independent adaptation (dB)')
fig.savefig(p/'transfer.png',dpi=170)
