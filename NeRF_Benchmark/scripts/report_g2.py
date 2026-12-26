"""Summarize only verified G2 cells. D=cube, I=initialization, T=background optical thickness."""
from run_g2 import *
import json
from PIL import Image
import numpy as np,csv
import matplotlib.pyplot as plt
def save(name,rows):
    with (R/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
rows=[]
for name,tag,loss in cells():
    p=folder(name,tag,loss)
    rec=json.loads((p/'result.json').read_text())
    test=rec['test']
    per=json.loads((R/(p.name+'-eval.json')).read_text())
    label=('' if tag=='G3' and loss=='tau' else tag)+('T' if loss=='tau' else '')
    h=rec['history']
    rows.append(dict(scene=name,variant=label,decoder=tag,loss=loss,initial_bg=h[0]['bg'],val300=h[4]['psnr'],
                     val1000=h[5]['psnr'],**{k:test[k] for k in ['psnr','fgpsnr','iou','bg','leak']},
                     **{k:float(np.mean([r[k] for r in per])) for k in ['ssim','lpips']}))
save('comparison',rows)
order=['G3','D','I','T','DI','DT','IT','DIT','F6','F6T','G5','G5T']
effects=[]
for name in trainer.targets:
    by={r['variant']:r for r in rows if r['scene']==name}
    for k in order:
        print(name,k,*[round(by[k][v],4) for v in ['initial_bg','val300','psnr','fgpsnr','iou','bg','ssim','lpips']])
    for c in 'DIT':
        for k in order[:8]:
            if c in k: continue
            dest=''.join(t for t in 'DIT' if t in k+c)
            effects.append(dict(scene=name,change=c,start=k,end=dest,**{v:by[dest][v]-by[k][v] for v in ['psnr','fgpsnr','iou','bg','ssim','lpips','val300']}))
save('effects',effects)
fig,axes=plt.subplots(4,9,figsize=(16,8))
for i,(name,title) in enumerate(zip(trainer.targets,['Newcap V1','Lego'])):
    for j,k in enumerate(['G3','D','I','T','DIT','F6','G5','G5T']):
        row=next(r for r in rows if r['scene']==name and r['variant']==k)
        img=np.array(Image.open(folder(name,row['decoder'],row['loss'])/'test32.png'))
        for y,tile in enumerate(np.split(img,4,axis=1)):
            if y<2 and j:continue
            ax=axes[2*i+y%2,0 if y<2 else j+1]
            ax.imshow(tile)
            if i==0 and y%2==0: ax.set_title('Reference' if y==0 else k)
    axes[2*i,0].set_ylabel(title)
    axes[2*i+1,0].set_ylabel('Opacity')
for a in axes.flat:a.set_xticks([]);a.set_yticks([])
fig.tight_layout()
fig.savefig(R/'comparison.png',dpi=140)
fig,axes=plt.subplots(2,2,figsize=(11,7))
for j,(name,title) in enumerate(zip(trainer.targets,['Newcap V1','Lego'])):
    for k in ['G3','D','I','T','DIT','F6','G5']:
        r=next(r for r in rows if r['scene']==name and r['variant']==k)
        h=json.loads((folder(name,r['decoder'],r['loss'])/'result.json').read_text())['history']
        for i,metric in enumerate(['psnr','bg']):
            ax=axes[i,j]
            ax.plot([v['step']+1 for v in h],[v[metric] for v in h],marker='.',label=k)
            ax.set_xscale('log')
            ax.set_xticks([1,11,101,301,1001,3001],['0','10','100','300','1k','3k'])
            ax.grid(alpha=.2)
            ax.set_ylabel('Validation PSNR (dB)' if not i else 'Background opacity')
            if not i:ax.set_title(title)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=7)
fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(R/'curves.png',dpi=150)
