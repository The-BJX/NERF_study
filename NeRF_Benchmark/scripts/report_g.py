"""Audit Track G and matched F2 runs, then plot fixed-view and quality comparisons."""
import json,csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
root=Path('experiments/track_g1')
load=lambda p:json.loads(p.read_text())
names={'F0':'Scratch','F1':'P2','F6':'G0 / F6','G1':'Solid','G2':'Shell','G3':'Hybrid','G4':'Occupancy','G5':'Calibrated'}
colors=['#646464','#4465ac','#171b24','#dd7650','#21958c','#8755bf','#b98819','#ba2764']
rows=[]
fig,axes=plt.subplots(1,2,figsize=(11,5))
grid,panels=plt.subplots(2,9,figsize=(17,5))
for j,target in enumerate(['newcap_v1','lego']):
    for k,(tag,label) in enumerate(names.items()):
        src=Path('experiments/track_f2')/f'{target}-206-{tag}' if k<3 else root/f'{target}-{tag}'
        rec=load(src/'result.json')
        h=load(src/'history.json')
        frames=[v['frame'] for v in h if v['step']]
        ids=rec['ids']
        cfg=[rec['settings'][key] for key in ['seed','width','batch','chunk','steps','fast','jitter']]
        if k==0: reference=(frames,ids,cfg,rec['archive'])
        assert reference==(frames,ids,cfg,rec['archive'])
        assert len(frames)==3000 and set(frames)<=set(ids['train'])
        assert not set(ids['train'])&set(ids['test']+ids['val'])
        assert [v['index'] for v in rec['views']]==ids['test']
        metrics=rec['metrics']
        for key in ['psnr','fg_psnr','lpips','ssim','iou','leak']:
            assert np.isclose(metrics[key],np.mean([v[key] for v in rec['views']]))
        curve=[v for v in h if v['step']>=50 and 'val' in v]
        x=np.array([v['step'] for v in curve])
        y=np.array([v['val'] for v in curve])
        auc=np.average((y[:-1]+y[1:])/2,weights=np.diff(np.log(x)))
        axes[j].plot(x,y,'o-',color=colors[k],ms=3,label=label)
        axes[j].set(xscale='log',title=['Newcap V1','Lego'][j],xlabel='Adaptation step',ylabel='Validation PSNR (dB)')
        axes[j].set_xticks(x,labels=x)
        axes[j].grid(alpha=.15)
        row=dict(target=target,tag=tag,label=label,pre=rec['pre_seconds'],adapt=curve[-1]['seconds'],
                 auc=auc,**{'val'+str(i):v for i,v in zip(x,y)},**metrics)
        rows.append(row)
        folder=Path('results/images')/rec['id']/str(ids['test'][0])
        if not k: panels[j,0].imshow(Image.open(folder/'gt.png'))
        panels[j,k+1].imshow(Image.open(folder/'rgb.png'))
        print(target,tag,*[round(row[key],3) for key in ['pre','adapt','val300','auc','fg_psnr','psnr','ssim','lpips','iou']])
for ax in panels.flat: ax.set(xticks=[],yticks=[])
for ax,name in zip(panels[0],['Reference',*names.values()]): ax.set_title(name)
for ax,name in zip(panels[:,0],['Newcap V1','Lego']): ax.set_ylabel(name)
grid.tight_layout()
grid.savefig(root/'views.png',dpi=150)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4)
fig.tight_layout(rect=[0,.12,1,1])
fig.savefig(root/'curves.png',dpi=150)
with (root/'comparison.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
