"""Audit paired training frames and summarize the twelve Phase F1 runs."""
import csv,json
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

root=Path('experiments/track_f')
tags=['F0','F0a','F1','F4','F5','F6']
names=['Scratch','Frozen random','P2','Geometry','Appearance','Pair']
colors=['#555555','#adadad','#1561ac','#12856f','#9f549e','#d35919']
rows=[]
fig,axes=plt.subplots(1,2,figsize=(11,4.6))
grid,panels=plt.subplots(2,7,figsize=(14,5))
for j,target in enumerate(['newcap_v1','lego']):
    ax=axes[j]
    for col,(tag,name,color) in enumerate(zip(tags,names,colors)):
        folder=root/(tag+'-'+target)
        rec=json.loads((folder/'result.json').read_text())
        hist=json.loads((folder/'history.json').read_text())
        frames=[h['frame'] for h in hist if h['step']]
        if col==0: paired=frames,rec['ids']
        assert (frames,rec['ids'])==paired and set(frames)<=set(rec['ids']['train']) and len(frames)==1000
        assert [v['index'] for v in rec['views']]==rec['ids']['test']
        curve={h['step']:h['val'] for h in hist if 'val' in h and h['step']>=50}
        ax.plot(list(curve),list(curve.values()),'o-',label=name,color=color,ms=4)
        x=np.log(list(curve))
        auc=np.average((np.array(list(curve.values()))[:-1]+list(curve.values())[1:])/2,weights=np.diff(x))
        rows.append(dict(target=target,tag=tag,name=name,**rec['metrics'],val_log_auc=auc,
                         **{'val_'+str(k):v for k,v in curve.items()},
                         **{k:rec[k] for k in ['seconds','pre_seconds','peak_MB']}))
        path=Path('results/images')/rec['id']/str(rec['ids']['test'][0])
        if col==0: panels[j,0].imshow(Image.open(path/'gt.png'))
        panels[j,col+1].imshow(Image.open(path/'rgb.png'))
    ax.set(xscale='log',xlabel='Adaptation updates',ylabel='Validation PSNR (dB)',title=['Newcap V1','Lego'][j])
    ax.set_xticks(list(curve),labels=list(curve))
    ax.grid(alpha=.2)
    panels[j,0].set_ylabel(['Newcap V1','Lego'][j])
for ax,title in zip(panels[0],['Reference']+names): ax.set_title(title)
for ax in panels.flat:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=6)
fig.tight_layout(rect=(0,.09,1,1))
grid.tight_layout()
fig.savefig(root/'validation.png',dpi=160)
grid.savefig(root/'views.png',dpi=150,bbox_inches='tight')
with (root/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
