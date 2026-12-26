"""Generate portable, synchronized training comparisons from native recordings."""
from show_motion import canvas,label,place,cell,frame,gif,Image,scenes,np,colormaps
from native_geo import *
from html import escape
import show_charts as chart
import matplotlib.pyplot as plt
H=R/'movies';H.mkdir(exist_ok=True)
chart.C=R/'charts';chart.C.mkdir(exist_ok=True)
labels=dict(random='Random background',white='White background',jitter='Color direction jitter',mask='Mask loss',mask_jitter='Mask + jitter',tau='Background thickness',tau_jitter='Thickness + jitter',free='Free space only',rows='Upper-row weighting',frozen_random='Frozen random decoder',P2='Chair + Materials',F6='Designed pair',P2_tune='Chair pair / full tuning',F6_tune='Designed pair / full tuning',P2_mask_jitter='Chair pair + mask + jitter',F6_mask_jitter='Designed pair + mask + jitter',solid='Solid interior',shell='Surface shell',hybrid='Hybrid density',occupancy='Local occupancy',calibrated='Hybrid then images',hybrid_mask='Hybrid + mask',hybrid_tau='Hybrid + thickness',calibrated_mask='Calibrated + mask',calibrated_tau='Calibrated + thickness',F6_mask='Designed pair + mask',F6_tau='Designed pair + thickness',gs_white='White background',gs_random='Random background',gs_rows='Upper-row weighting',gs_jitter='Direction jitter',gs_mask='Mask loss',gs_log='Projected log transmission',gs_mask_jitter='Mask + jitter',gs_log_jitter='Log transmission + jitter',gs_free='Projected free space',gs_residual='Signed color correction',gs_finetune='Harmonic fine-tuning')
labels['stock']='Original binary / random'
groups=[
('binary','Original and instrumented binaries','stock random'),
('background','Background and direction','white random jitter rows'),
('mask','Learning the silhouette','random mask mask_jitter'),
('opacity','Clearing empty space','mask tau free tau_jitter'),
('transfer','What does the decoder transfer?','random frozen_random P2 F6'),
('tune','Freezing versus updating the decoder','P2 P2_tune F6 F6_tune'),
('combined','Combining transfer with direction jitter','mask_jitter P2_mask_jitter F6_mask_jitter'),
('direct','Supervising known geometry','solid shell hybrid occupancy'),
('recovery','Does thickness supervision help?','hybrid hybrid_mask hybrid_tau calibrated'),
('calibration','Image calibration and background loss','calibrated calibrated_mask calibrated_tau'),
('image','Image pretraining and background loss','F6 F6_mask F6_tau'),
('gs_background','Gaussian backgrounds and direction','gs_white gs_random gs_jitter gs_rows'),
('gs_opacity','Gaussian foreground separation','gs_random gs_mask gs_log gs_free'),
('gs_joint','Gaussian appearance and coverage','gs_jitter gs_mask_jitter gs_log_jitter')]
def movie(name,key,title,tags):
    r=[db[name,k][1] for k in tags]
    p=[db[name,k][0] for k in tags]
    assert all(a['camera']==r[0]['camera'] and a['ids']==r[0]['ids'] for a in r)
    dest=H/(name+'_'+key+'.gif')
    if dest.exists():return dest
    solo=len(tags)==1
    frames=[]
    for rows in zip(*(a['history'] for a in r)):
        k=rows[0]['step']
        assert all(v['step']==k for v in rows)
        caption='Gaussian splatting' if tags[0].startswith('gs') else 'Instant-NGP'
        im,d=canvas(scenes[name]+'   /   '+title,f"{caption}    •    Validation camera {r[0]['camera']}    •    Update {k:,} of {r[0]['steps']:,}",1120,640)
        if solo:
            for i,(mode,text) in enumerate([('ref','Reference'),('rgb','Prediction'),('error','Error × 3'),('alpha','Opacity'),('depth','Depth')]):
                x=20+i*218
                label(d,(x,125),text,21,205,'white')
                place(im,cell(p[0],k,mode),x,167,208,252)
            for j,(m,text,scale) in enumerate([('psnr','Image quality',38),('iou','Overlap',1),('bg','Background opacity',1)]):
                x=27+j*367
                label(d,(x,467),text+f"   {rows[0][m]:.3f}"+(' dB' if j==0 else ''),17,330,'#63e1ca')
                vals=r[0]['history'][:len(frames)+1]
                d.line((x,570,x+321,570),'#627386')
                for a,v in enumerate(vals):
                    xx=x+321*a/(len(r[0]['history'])-1);yy=570-70*min(1,v[m]/scale)
                    d.ellipse((xx-2,yy-2,xx+2,yy+2),'#ffcf81')
            line='Recorded snapshots in sequence. The time between updates varies. Depth is camera-axis distance.'
        else:
            w=1070//len(tags)
            for j,(q,tag,v) in enumerate(zip(p,tags,rows)):
                x=25+j*w
                label(d,(x,100),labels[tag],20,w-12,'white')
                for y,mode in [(137,'rgb'),(350,'alpha')]:place(im,cell(q,k,mode),x,y,w-13,205)
                label(d,(x,558),f"{v['psnr']:.2f} dB    /    overlap {v['iou']:.3f}",16,w-15,'#ffcf81')
            line='Top   Rendered color      /      Bottom   Opacity      /      Shared validation view, white evaluation background'
        label(d,(25,600),line,17,1070,'white')
        d.rectangle((0,634,1119*k/r[0]['steps'],639),'#63e1ca')
        frames.append(frame(im))
    gif(dest,frames,[190]*(len(frames)-1)+[1450]);im.save(dest.with_suffix('.png'))
    return dest
def source(tag):
    dest=H/('source_'+tag+'.gif')
    if dest.exists():return dest
    p=R/tag;r=data(p/'result.json');frames=[]
    for row in r['history']:
        direct=isinstance(row,dict)
        k=(row if direct else row[0])['step']
        t='Central slice    /    Color at fixed direction and log density' if direct else 'Source validation    /    Color and opacity'
        im,d=canvas(labels[tag]+'   /   Native pretraining',f'{t}    •    Update {k:,}'+(' after 3,000 direct updates' if tag=='calibrated' else ''),960,620)
        for j,n in enumerate(r['sources']):
            x=25+460*j
            label(d,(x,98),n.replace('f_geometry','Mechanical object').replace('f_appearance','Reflective object').title(),19,430,'white')
            for i,mode in enumerate(['color','sigma'] if direct else ['rgb','alpha']):
                place(im,cell(p/n,k,mode),x,137+222*i,430,212)
        label(d,(25,586),'Density spans 0.01 to 1,000. Slice colors are point samples, not camera renders.' if direct else 'Separate object grids with shared density and color networks.',17,900,'#ffcf81')
        frames.append(frame(im))
    gif(dest,frames,[200]*(len(frames)-1)+[1300]);im.save(dest.with_suffix('.png'))
    return dest
def publish():
    total=process()
    values={(v['scene'],v['tag']):v for v in total}
    items=[];pairs=[]
    def add(title,f):items.append((title,f.relative_to(R).as_posix()))
    for name in scenes:
        for key,title,ts in groups:
            tags=ts.split()
            if name=='lego':tags=[x for x in tags if x not in ['rows','gs_rows']]
            if not all((name,k) in db for k in tags):continue
            add(scenes[name]+' · '+title,movie(name,key,title,tags))
        for code,ttl,keys in [('appearance','Background, jitter and masks',['stock']+list(labels)[:9]),('transfer','Native transfer',list(labels)[9:16]+['random']),('density','Known source geometry',list(labels)[16:27]+['F6']),('gaussians','Gaussian splatting',[k for k in labels if k.startswith('gs_') and k not in ['gs_finetune','gs_residual']]+['gs_residual','gs_finetune'])]:
            rows=[(labels[k],values[name,k]) for k in keys if (name,k) in values]
            if not rows:continue
            key=name+'_'+code
            chart.compare(key,scenes[name]+'   /   '+ttl,'Held-out cameras    /    6,000 target updates'+('    /    final two rows add color fitting' if code=='gaussians' else '')+'    /    depth agreement is a proxy',rows,('fg_psnr','iou','agreement15'),('Foreground dB ↑','Overlap ↑','Depth agreement ↑'))
            add(scenes[name]+' · '+ttl,chart.C/(key+'.png'))
        for x,y in [('stock','random'),('white','random'),('random','jitter'),('mask','mask_jitter'),('random','mask'),('mask','tau'),('mask_jitter','tau_jitter'),('random','free'),('random','rows'),('random','P2'),('random','F6'),('frozen_random','P2'),('frozen_random','F6'),('P2','P2_tune'),('F6','F6_tune'),('P2','P2_mask_jitter'),('F6','F6_mask_jitter'),('F6','hybrid'),('hybrid','calibrated'),('hybrid_mask','hybrid_tau'),('calibrated_mask','calibrated_tau'),('F6_mask','F6_tau'),('gs_white','gs_random'),('gs_random','gs_jitter'),('gs_random','gs_rows'),('gs_random','gs_mask'),('gs_mask','gs_log'),('gs_mask','gs_mask_jitter'),('gs_log','gs_log_jitter'),('gs_random','gs_free'),('gs_random','gs_residual'),('gs_random','gs_finetune')]:
            if (name,x) not in values or (name,y) not in values:continue
            pairs.append(dict(scene=name,control=x,variant=y,**{m:values[name,y][m]-values[name,x][m] for m in ['fg_psnr','psnr','lpips','iou','leak','agreement15','coverage15']}))
        for group,variants in [('Image transfer',['random','frozen_random','P2','F6','F6_tune']),('Density transfer',['random','hybrid','hybrid_mask','hybrid_tau','calibrated'])]:
            fig,axes=plt.subplots(1,2,figsize=(13,6))
            fig.subplots_adjust(left=.065,right=.975,top=.74,bottom=.24)
            for ax,(metric,label_) in zip(axes,[('psnr','Quality in dB'),('iou','Silhouette overlap')]):
                for k,c in zip(variants,['#235497','#b05531','#209071','#764080','#d38400']):
                    h=db[name,k][1]['history']
                    ax.plot([pt['step'] for pt in h],[pt[metric] for pt in h],color=c,label=labels[k],lw=2,marker='.',ms=4)
                ax.set_xscale('log');ax.set_xticks([1,10,100,300,1000,6000],['1','10','100','300','1,000','6,000'])
                ax.set_title(label_,loc='left');ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
            fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
            key=name+'_'+group.replace(' ','_')
            chart.save(fig,key,scenes[name]+'   /   '+group,'One validation camera   /   target updates after initialization   /   logarithmic horizontal axis')
            add(scenes[name]+' · '+group+' over time',chart.C/(key+'.png'))
    sources=[]
    for k in ['P2','F6','solid','shell','hybrid','occupancy','calibrated']:
        r=data(R/k/'result.json')
        sources.append(dict(tag=k,name=labels[k],objects=' + '.join(r['sources']),updates=r['steps'],seconds=r['seconds'],decoder=r['decoder'],grid1=r['grids'][0],grid2=r['grids'][1]))
        if (R/k/'result.json').exists():add('Source · '+labels[k],source(k))
    write(R/'sources.csv',sources)
    for (n,k) in sorted(db):
        title=('Gaussians' if k.startswith('gs_') else 'Instant-NGP')+' · '+labels[k]
        add(scenes[n]+' · '+title,movie(n,'single_'+k,title,[k]))
    write(R/'differences.csv',pairs)
    write(R/'catalog.csv',[dict(title=t.replace('·','-'),path=f) for t,f in items])
    write(R/'methods.csv',[dict(tag=k,description=v) for k,v in labels.items()])
    html='''<!doctype html><meta charset="utf-8"><title>Native renderer experiments</title><style>body{background:#101f33;color:white;font:17px system-ui;margin:2% 4%}a{color:#63e1ca}select,button{padding:10px;background:#213751;color:white;font:inherit;max-width:100%}img{width:100%;height:67vh;object-fit:contain}p{color:#a8c6da}h2{margin:8px 0}</style><h2>What transfers across renderers?</h2><p>Recorded learning progress on validation cameras. Charts summarize all held-out cameras. The clips are sampled more often early in training.</p><button id="back">←</button><select id="menu">'''+''.join(f'<option value="{f}">{escape(t)}</option>' for t,f in items)+'''</select><button id="next">→</button><a id="full"><img id="figure"></a><a href="results.csv">Results</a> · <a href="differences.csv">Paired changes</a> · <a href="history.csv">Training</a> · <a href="views.csv">Per view</a> · <a href="methods.csv">Key</a> · <a href="README.md">Study notes</a><script>const m=document.getElementById('menu');function show(i){m.selectedIndex=(i+m.length)%m.length;document.getElementById('figure').src=document.getElementById('full').href=m.value}m.onchange=()=>show(m.selectedIndex);document.getElementById('back').onclick=()=>show(m.selectedIndex-1);document.getElementById('next').onclick=()=>show(m.selectedIndex+1);show(0)</script>'''
    (R/'index.html').write_text(html,encoding='utf8')
    print('catalog',len(items))
if __name__=='__main__':
    db={(r['name'],r['tag']):(p,r) for p,r in records()}
    publish()
