import csv,json,numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
root=Path(__file__).resolve().parents[1]/'overnight'
rows=list(csv.DictReader(open(root/'table.csv')))
d={(r['split'],r['case'],int(r['seed']),int(r['steps'])):r for r in rows}
splits=['newcap_v1','newcap_v2','lego_high']
names=['Newcap low to high','Newcap high to low','Lego high']
cases=['A1','B1','E1','R1','J1','M1','H1','P1','Q1','BM1','FM1']
labels=['Original','Fixed RGB direction','Spatial density','Angular penalty','Jitter','Mask','Mask + jitter','Relative angle','Median angle','Fixed RGB + mask','Both fixed + mask']
metrics=['psnr','fg_psnr','iou','lpips']
fig,ax=plt.subplots(1,4,figsize=(14,6))
for k,key in enumerate(metrics):
 arr=np.array([[np.mean([float(d[s,c,z,3000][key])-float(d[s,'A1',z,3000][key]) for z in [206,207,208]]) for s in splits] for c in cases])
 lim=np.max(abs(arr))
 a=ax[k]
 a.imshow(arr,cmap='RdBu_r' if key=='lpips' else 'RdBu',vmin=-lim,vmax=lim,aspect='auto')
 a.set_yticks(range(len(labels)),labels if not k else ['']*len(labels))
 a.set_xticks(range(3),['Low → high','High → low','Lego high'],fontsize=8)
 a.set_title(['PSNR (dB)','Foreground PSNR (dB)','Silhouette IoU','LPIPS'][k])
 for (i,j),v in np.ndenumerate(arr):
  a.text(j,i,f'{v:+.3f}',ha='center',va='center',color='white' if abs(v)>.6*lim else 'black',fontsize=9)
fig.suptitle('Change versus original with random backgrounds | Mean of 3 paired seeds | Blue favors intervention')
fig.tight_layout();fig.savefig(root/'effects.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(6,6,figsize=(12,12))
for i,s in enumerate(splits):
 for j,c in enumerate(['A1','A1','E1','M1','H1','Q1']):
  p=root/f'ce3-{s}-{c[:-1]}-1-206-3000'
  rec=json.loads((p/'result.json').read_text());v=rec['views'][0]
  folder=Path('results/images',rec['id'],str(v['index']))
  for k,key in enumerate(['gt' if not j else 'rgb','alpha']):
   a=ax[i*2+k,j]
   if j==0 and k:
    a.text(.5,.5,names[i]+'\nOpacity →',ha='center',va='center',transform=a.transAxes)
   else:a.imshow(Image.open(folder/(key+'.png')),cmap='gray',vmin=0,vmax=255)
   a.axis('off')
for a,l in zip(ax[0],['Reference','Original','Spatial','Mask','Mask + jitter','Median angle']):a.set_title(l)
fig.tight_layout();fig.savefig(root/'panels.png',dpi=150);plt.close(fig)
with (root/'pairs.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['split','method','control','metric','paired_mean','sample_sd','seed206','seed207','seed208'])
 for s in splits:
  for c,b in [('H1','M1'),('H1','A1'),('Q1','M1'),('R1','E1'),('M1','E1'),('J1','E1'),('P1','M1')]:
   for key in metrics+['leak','val']:
    diff=[float(d[s,c,z,3000][key])-float(d[s,b,z,3000][key]) for z in [206,207,208]]
    w.writerow([s,c,b,key,np.mean(diff),np.std(diff,ddof=1),*diff])
    if c=='H1' and b=='M1' and key in ['psnr','fg_psnr','lpips']:print(s,key,np.round(diff,3))
