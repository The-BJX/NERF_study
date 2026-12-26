"""Per-study charts with matching cohorts. Only read recorded measurements."""
from show_motion import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
C=R/'charts'
C.mkdir(exist_ok=True)
files=['results/all_runs','random_bg/comparisons/pilot','row_bias/paired','color_extrapolation/phase2/summary','color_extrapolation/overnight/means','color_extrapolation/occlusion_phase1/summary','color_extrapolation/occlusion_phase2/comparison','transfer/trackA','transfer/BC','track_d/summary','track_e/1000/summary','track_e/1000/retention','track_f/summary','track_f2/summary','track_g1/comparison','density/metrics','track_g2/comparison']
paths=[(P() if k.startswith('results') else E)/(k+'.csv') for k in files]
def rows(i,**conds):
    with paths[i].open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in conds.items())]
def save(fig,key,title,sub):
    fig.text(.035,.931,title,size=21,weight='bold',color='#122c43')
    fig.text(.035,.872,sub,size=12,color='#416179')
    fig.savefig(C/(key+'.png'),dpi=125)
    plt.close(fig)
readable=dict(A1='Original',B1='Constant direction',BM1='Constant + mask',E1='Spatial density',FM1='Independent + mask',H1='Direction jitter + mask',M1='Mask control',J1='Jitter control',P1='Sequential transfer',P2='Frozen decoder',P3='Slow decoder',P4='Coordinate prior',P5='Object codes',P6='Codes + local grid',P7='Random support',P8='Elevation support',P0='Random field',S0='No penalty',S1='Thickness',S2='Log thickness',S3='Invisibility',S4='Low contribution',S5='Free space',S6='Free + hidden',S7free='Free filter',S7hidden='Hidden filter',C0='Penalty + jitter',C1='Transfer only',C2='Transfer + free space',C3='Hidden prior',C4='Combined',R3='Color correction',R7='Residual jitter',E0='Frozen',E2='Inheritance',E3='Replay',E4='Gated replay')
def compare(key,title,sub,records,metrics=('fg_psnr','iou','lpips'),labels=('Foreground quality ↑  dB','Silhouette overlap ↑','Perceptual error ↓')):
    if not records:print('no data',key);return
    titles=readable.copy()
    if key=='04_jitter':titles.update(P1='Spatial control',Q1='Spatial control')
    if key=='09_continual':titles.update(E1='Local updates')
    if key=='04_jitter':records=[v for v in records if v[0] in ('A1','B1','BM1','E1','FM1','H1','M1')]
    records=[(titles[k]+' ('+k+')' if k in titles else k,r) for k,r in records]
    n=len(records)
    fig,ax=plt.subplots(1,len(metrics),figsize=(13,max(5,2.2+n*.43)),squeeze=False)
    fig.subplots_adjust(left=.265,right=.97,top=.736,bottom=.07,wspace=.25)
    for i,(m,l) in enumerate(zip(metrics,labels)):
        a=ax[0,i]
        vals=[float(r[m]) for _,r in records]
        high=max(max(vals),.0001)
        low=min(min(vals),0)
        for j,v in enumerate(vals):
            a.barh(j,v,color=('#177f77' if j%2==0 else '#355b86') if v>=0 else '#c75837',height=.59)
            a.text(max(0,v)+(high-low)*.024,j,f'{v:.3f}' if abs(v)<2 else f'{v:.2f}',va='center',fontsize=10)
        a.set_xlim(low,high+.36*(high-low))
        a.set_yticks(range(n),[r[0] for r in records] if not i else ['']*n)
        a.invert_yaxis()
        a.set_title(l,loc='left',fontsize=12,weight='bold',color='#122c43')
        a.spines[:].set_visible(False)
        a.tick_params(length=0,labelsize=10)
        a.set_xticks([])
    save(fig,key,title,sub)
def archive():
    s='newcap_v1'
    note='Newcap V1   /   3,000 updates   /   archived test views'
    compare('00_benchmark','How well does each representation transfer to a new angle?',note+'   /   upstream fields use our common renderer',[(names.get(r['method'],{'nv':'Instant-NGP CUDA','graph':'3D Gaussian splatting'}.get(r['method'],r['method'])),r) for r in rows(0,split=s,steps=3000) if r['method'] in ['nv','graph','classic','hash','ku','tu','ru','nu']])
    for i,title,slug in [(1,'Changing the background','background'),(2,'Weighting the upper image rows','row_weights')]:
        data=[]
        for r in rows(i):
            k=r['white_id' if i==1 else 'baseline']
            if not k.startswith(s+'-') or '-3000-' not in k:continue
            if i==2 and (r['row_bias']!='0.5' or 'randbg' not in k):continue
            m=k.split('-')[1]
            if m in ['graph','nv','classic','hash','ku','tu','ru','nu']:data.append((names.get(m,{'graph':'3D Gaussian splatting','nv':'Instant-NGP CUDA'}.get(m,m)),r))
        compare('0'+str(i)+'_'+slug,title,note+'   /   paired changes from '+('white' if i==1 else 'uniform weights, random background'),data,('delta_fg_psnr','delta_iou','delta_lpips'),('Δ foreground dB ↑','Δ overlap ↑','Δ perceptual error ↓'))
    compare('03_color','Which viewing information matters?','Newcap V1   /   archived direction controls',[(r['variant'],r) for r in rows(3,split=s)])
    compare('04_jitter','Changing the direction seen by the color network',note+'   /   means as recorded, see seed counts in source',[(r['case'],r) for r in rows(4,split=s,steps=3000)])
    compare('05_occlusion','Can hidden samples learn more effectively?',note,[(r['case'],r) for r in rows(6,split=s,steps=3000)])
    compare('06_hidden','Penalizing density in unseen regions',note,[(r['case'],r) for r in rows(7,split=s,steps=3000)])
    compare('07_transfer','What should an object inherit?',note,[(r['case'],r) for r in rows(8,scene=s,n=3000)])
    compare('08_residual','How much of the decoder should change?','12,000 updates   /   archived summary   /   main variants and reference',[(r['name'],r) for r in rows(9,n=12000) if r['name'] in ['P2','R0-M','R1','R2','R3','R4-M','R5','R6','R7']])
    compare('09_continual','What survives sequential adaptation?','Lego → Pos3b → Newcap V1   /   last object   /   1,000 updates per object',[(r['method'],r) for r in rows(10,path='lego-pos3b-newcap_v1')],('fg','iou','seconds'),('Foreground quality ↑  dB','Silhouette overlap ↑','Fit time ↓  seconds'))
    compare('10_pair','Can two designed objects teach a useful decoder?',note+'   /   average of three adaptation seeds',[(name,{m:np.mean([float(r[m]) for r in rows(13,target=s,variant='F'+str(i))]) for m in ['fg_psnr','iou','lpips']}) for i,name in enumerate(['Scratch','Chair + Materials','Chair','Materials','Geometry','Appearance','Designed pair','Drums + Ficus'])])
    compare('11_direct','When the source geometry is known',note,[(r['label'],r) for r in rows(14,target=s)])
    compare('12_repair','Which changes recover the silhouette?',note,[(name,r) for name,r in zip(['Hybrid','Thickness','Domain','Domain + thickness','Initialization','Initialization + thickness','Domain + initialization','All three','Image pair','Image pair + thickness','Calibrated','Calibrated + thickness'],rows(16,scene=s))],('fgpsnr','iou','lpips'))
def dump(file,items):
    with (R/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader();w.writerows(items)
def current():
    total=[];history=[];views=[];diffs=[]
    for scene,title in scenes.items():
        data={}
        for tag in names:
            f=R/(scene+'-'+tag)/'result.json'
            if not f.exists():continue
            r=json.loads(f.read_text())
            assert len(r['history'])==38 and r['history'][-1]['step']==6000
            assert not set(r['ids']['train'])&set(r['ids']['test'])
            if data:assert next(iter(data.values()))['ids']==r['ids']
            data[tag]=r
            meta=dict(scene=scene,method=names[tag],tag=tag)
            total.append(dict(**meta,seed=r['seed'],updates=6000,training_seconds=r['history'][-1]['seconds'],tests=len(r['views']),**r['metrics']))
            history.extend(dict(**meta,points='')|h for h in r['history'])
            views.extend(meta|v for v in r['views'])
        if not data:continue
        compare(scene+'_test',title+'   /   What changes on unseen cameras?',f"6,000 updates   /   {len(r['views'])} test cameras   /   white evaluation   /   one seed per implementation   /   unequal compute",[(names[k],v['metrics']) for k,v in data.items()])
        changes=[]
        for old,new,topic in [('gs_white','gs_random','Gaussian background'),('gs_random','gs_jitter','Gaussian jitter'),('gs_random','gs_rows','Upper-row weighting'),('nv_white','nv_random','CUDA background'),('scratch','jitter','PyTorch jitter'),('scratch','P2','Chair + Materials'),('scratch','F6','Designed pair'),('G3','G3T','Hybrid + thickness'),('G5','G5T','Calibrated + thickness'),('F6','F6T','Image pair + thickness')]:
            if old not in data or new not in data:continue
            r={m:data[new]['metrics'][m]-data[old]['metrics'][m] for m in ['fg_psnr','iou','leak','psnr','lpips']}
            changes.append((topic,r))
            diffs.append(dict(scene=scene,control=old,variant=new,**r))
        compare(scene+'_changes',title+'   /   Which changes helped?', 'Test differences   /   background versus white, jitter versus no jitter, pretraining versus scratch, thickness versus mask loss',changes,('fg_psnr','iou','leak'),('Δ foreground dB ↑','Δ overlap ↑','Δ leakage ↓'))
        for slug,tags in [('baseline',['gs_white','gs_random','gs_jitter','nv_white','nv_random']),('transfer',['scratch','jitter','P2','F6']),('density',['G3','G3T','G5','G5T','F6','F6T'])]:
            if not set(tags)<=set(data):continue
            fig,axes=plt.subplots(1,2,figsize=(13,6))
            fig.subplots_adjust(left=.07,right=.97,top=.74,bottom=.24)
            for a,(m,l) in zip(axes,[('psnr','Image quality in dB'),('iou','Silhouette overlap')]):
                for k,c in zip(tags,['#186caa','#cf5726','#00837d','#8f4b90','#bc8c20','#374344']):
                    h=data[k]['history']
                    a.plot([v['step'] for v in h],[v[m] for v in h],color=c,label=names[k],lw=2,marker='.',ms=4)
                a.set_xscale('log');a.set_xticks([1,10,100,300,1000,6000],['1','10','100','300','1,000','6,000'])
                a.set_title(l,loc='left');a.grid(alpha=.2);a.spines[['top','right']].set_visible(False)
            fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
            save(fig,scene+'_'+slug,title+'   /   Learning over 6,000 updates',f"Validation camera {data[tags[0]]['camera']} only   /   logarithmic update axis   /   higher is better for both measures")
    dump('differences.csv',diffs);dump('test.csv',total);dump('validation.csv',history);dump('per_camera.csv',views)
if __name__=='__main__':archive();current()
