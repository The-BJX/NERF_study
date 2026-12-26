"""Summarize saved diagnostics. No model evaluations."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

folder=Path(__file__).resolve().parents[1]/'occlusion_phase1'
rows=[]
for p in sorted(folder.glob('ce3*.json')):
    _,scene,variant,bg,seed,steps=p.stem.split('-')
    m=json.loads(p.read_text())['metrics']
    g=m['groups']
    q=g['fg_occupied']
    v,h=q['visible'],q['hidden']
    with np.load(p.with_suffix('.npz')) as a:
        old,other=a['hidden'][:,4:],a['alt']
        test=a['test']
        support=a['support'][len(old):]
        best=a['best'][len(old):]
    weak=support==0
    strong=support>=2
    pairs=[]
    for frame in np.unique(test[:,2]):
        ix=(test[:,2]==frame)&(test[:,4]>.99)
        if (ix&weak).any() and (ix&strong).any():
            pairs.append(test[ix&weak,0].mean()-test[ix&strong,0].mean())
    row=dict(scene=scene,steps=int(steps),seed=int(seed),fg10=g['fg']['fractions'][0],
        fg01=g['fg']['fractions'][1],fg001=g['fg']['fractions'][2],
        bg01=g['bg']['fractions'][1],occupied01=q['fractions'][1],
        color_ratio=v[2]/h[2],density_ratio=v[3]/h[3],
        probes=len(old),visible_fraction=m['visible_elsewhere']/len(old),
        stronger_both=((other>old).all(1)).mean(),
        ntest=len(test),obstructed=m['obstructed'][0],no_projection=(best<0).sum(),
        exposed=(best>.5).mean(),weak=weak.mean(),strong=strong.mean(),
        weak_mse=test[weak,0].mean(),strong_mse=test[strong,0].mean(),
        weak_error_share=test[weak,0].sum()/test[:,0].sum(),
        thickness_ratio=test[weak,1].mean()/test[strong,1].mean(),
        paired_views=len(pairs),paired_delta=np.mean(pairs) if pairs else np.nan,
        norm_var=m['test'][2])
    rows.append(row)
with (folder/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
names={'newcap_v1':'Newcap V1','newcap_v2':'Newcap V2','lego_high':'Lego High'}
fig,axes=plt.subplots(1,3,figsize=(12,3.7),layout='constrained')
for i,(scene,label) in enumerate(names.items()):
    for steps in (3000,12000):
        group=[r for r in rows if r['scene']==scene and r['steps']==steps]
        if not group: continue
        avg={k:np.mean([r[k] for r in group]) for k in group[0] if k!='scene'}
        print(scene,steps,len(group),' '.join(f'{k}={v:.4g}' for k,v in list(avg.items())[2:]))
        if steps!=3000:continue
        for ax,keys in zip(axes,[['color_ratio','density_ratio'],['visible_fraction','stronger_both'],['weak','weak_error_share']]):
            for j,k in enumerate(keys):
                x=i+(j-.5)*.34
                scale=1 if ax==axes[0] else 100
                ax.bar(x,avg[k]*scale,width=.32,color=['#226782','#d58832'][j])
                ax.scatter([x]*len(group),[r[k]*scale for r in group],s=9,c='#222222')
axes[0].set_yscale('log')
for ax,title,labels in zip(axes,['Visible / hidden gradient (x)','Hidden probes (%)','Test pixels without support (%)'],
        [['Color','Density'],['Visible elsewhere','Both gradients larger'],['Pixel share','Squared error share']]):
    ax.set_title(title,fontsize=11)
    ax.set_xticks(range(3),names.values(),fontsize=9)
    ax.legend(ax.containers[:2],labels,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.11),ncol=2,frameon=False)
    ax.spines[['right','top']].set_visible(False)
fig.suptitle('H1 at 3,000 steps   |   Bars show seed means, dots show individual fits',fontsize=12)
fig.savefig(folder/'phase1.png',dpi=180)
