"""Aggregate and verify g_audit outputs."""
from g_reset import R,targets,sources,tags,controls,jobs,Path,np,json,Image
import csv
import matplotlib.pyplot as plt
read=lambda path:json.loads(path.read_text())
def save(key,rows):
    with (R/(key+'.csv')).open('w',newline='') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def flat(row):return {k:v for k,v in row.items() if k not in ['ids','views']}
scenes=sources+targets
titles=['Geometry','Appearance','Newcap V1','Lego']
rows=[]; curves=[]; seen={}; jobs_done={}
for name in sources:
    for tag in tags:
        for n in [32,128,256]:
            v=read(R/f'{name}-{tag}-original/{n}.json')
            rows.append(dict(scene=name,tag=tag,mode='original',samples=n,**flat(v)))
for name,tag,mode in jobs():
    file=R/f'{name}-{tag}-{mode}/result.json'
    if not file.exists(): continue
    z=read(file)
    jobs_done[name,tag,mode]=z
    assert len(z['history'])==8
    assert z['history'][0]['step']==0 and z['history'][-1]['step']==3000
    assert not set(z['test']['ids'])&set(z['history'][0]['ids']+z['frames'])
    if mode!='direct':
        val=z['grid'],z['pixels'],z['frames'],z['test']['ids']
        assert val==seen.setdefault(name,val) and len(z['frames'])==3000
    else: assert z['grid']==seen[name][0]
    meta=dict(scene=name,tag=tag,mode=mode)
    rows.append(dict(**meta,samples=32,**flat(z['test'])))
    curves.extend(dict(**meta,**flat(h)) for h in z['history'])
save('tests',rows);save('validation',curves)
def panel(key,columns,sets):
    fig,axes=plt.subplots(len(sets)*2,len(columns)+1,figsize=(2*(len(columns)+1),3.9*len(sets)))
    for j,name in enumerate(sets):
        for i,(tag,mode) in enumerate(columns):
            im=np.array(Image.open(R/f'{name}-{tag}-{mode}/test32.png'))
            for l,x in enumerate(np.split(im,4,axis=1)):
                if l<2 and i:continue
                ax=axes[2*j+l%2,0 if l<2 else i+1]
                ax.imshow(x)
                if j==0 and l%2==0: ax.set_title('Reference' if l==0 else tag+' '+mode.replace('original','').upper())
        axes[2*j,0].set_ylabel(titles[scenes.index(name)])
        axes[2*j+1,0].set_ylabel('Opacity')
    for ax in axes.flat:ax.set_xticks([]);ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(R/(key+'.png'),dpi=130);plt.close(fig)
panel('original',[(k,'original') for k in ['F6','G1','G2','G3','G4','G5']],sources)
if len(jobs_done)==32:
    panel('reset',[('G3','original'),('G3','direct'),('G3','mse'),('G3','tau'),('F6','mse'),('G5','mse')],sources)
    panel('transfer',[(k,m) for k in controls for m in ('mse','tau')],targets)
    fig,axes=plt.subplots(4,4,figsize=(14,10))
    for i,name in enumerate(scenes):
        for j,(key,label) in enumerate(zip(['bg','iou','psnr','bg_grad'],['Background opacity','Silhouette IoU','PSNR (dB)','Background gradient norm'])):
            ax=axes[i,j]
            for tag,color in zip(controls,['#c14434','#145997','#138264']):
                for m,ls in [('mse','--'),('tau','-')]:
                    h=jobs_done[name,tag,m]['history']
                    ax.plot([v['step']+1 for v in h],[max(v[key],1e-14) for v in h],ls,lw=1.6,color=color,label=tag+' '+m)
            ax.set_xscale('log');ax.set_xticks([1,51,301,3001],['0','50','300','3k'])
            if j==3:ax.set_yscale('log')
            if i==0:ax.set_title(label)
            if j==0:ax.set_ylabel(titles[i])
            ax.grid(alpha=.18)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=6)
    fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(R/'curves.png',dpi=150)
