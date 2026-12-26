import csv,json,numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
p=Path('experiments/transfer')
d={}
count=0
for r in csv.DictReader(open(p/'BC.csv')):
 a=p/r['id']
 z=json.loads((a/'result.json').read_text())
 count+=len(z['views'])
 assert all(np.isfinite(h.get('loss',0)) for h in json.loads((a/'history.json').read_text()))
 if z['pretrain']:
  obj=json.loads((p/'shared'/z['pretrain']/'manifest.json').read_text())['objects']
  assert z['object'] not in obj
 d[r['case'],int(r['n']),r['scene']]=r
print(len(d),count)
scenes=['newcap_v1','newcap_v2','lego_high']
def v(c,n,k='fg_psnr'):return np.array([float(d[c,n,s][k]) for s in scenes])
fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
cases=['P'+str(i) for i in range(1,9)]
for ax,n in zip(axes,[300,3000]):
 mat=[]
 for c,b in zip(cases,'11145666'):
  ref='scratchP'+b
  delta=v(c,n)-v(ref,n)
  mat.append(delta)
  print(n,c,*np.round([v(c,n,'pre')[0],v(c,n,'seconds').mean(),v(ref,n,'seconds').mean(),delta.mean(),(v(c,n,'lpips')-v(ref,n,'lpips')).mean()],3))
 ax.imshow(mat,cmap='RdBu',vmin=-6,vmax=6,aspect='auto')
 for (i,j),q in np.ndenumerate(mat):ax.text(j,i,f'{q:+.2f}',ha='center',va='center',color='white' if abs(q)>3 else 'black')
 ax.set_xticks(range(3),['Newcap V1','Newcap V2','Lego High']);ax.set_yticks(range(8),cases);ax.set_title(f'{n} target steps')
 for i in range(5):print('C'+str(i),v('C'+str(i),n).round(3))
 print([d['C1',n,s]['parent'] for s in scenes])
fig.suptitle('Foreground PSNR gain over architecture-matched scratch training (dB)')
fig.savefig(p/'BC.png',dpi=170)
for c in ['scratchP1','P3','scratchP6','P6']:
 print(c,v(c,300,'val100').round(2),v(c,300,'val').round(2),v(c,300,'seconds').round(2))
