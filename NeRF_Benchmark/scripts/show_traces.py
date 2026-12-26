"""Animate available optimization logs and fixed-checkpoint gradient probes."""
from show_motion import *
def curve(f):
    data=json.loads(f.read_text())
    nested=f.stem in ('history','metrics')
    k=f.parent.name if nested else f.stem
    h=data if isinstance(data,list) else data.get('history',[])
    if not h or not isinstance(h[0],dict):return
    items=[(r['step'],r.get('val',r.get('val_psnr'))) for r in h if r.get('val',r.get('val_psnr')) is not None]
    text='Validation quality   /   dB'
    if len(items)<2:
        items=[(r['step'],r['loss']) for r in h if r.get('loss') is not None]
        text='Training loss   /   run-specific units'
    if len(items)<2:return
    dest=O/('trace_'+hashlib.sha256(str(f).encode()).hexdigest()[:16]+'.gif')
    ii=np.linspace(1,len(items),min(18,len(items)),dtype=int)
    if not dest.exists():
        x,y=np.array(items,dtype=float).T
        if not np.isfinite(y).all():return
        low=min(y);high=max(y)
        pts=list(zip((70+622*x/max(x)).astype(int),(276-153*(y-low)/max(high-low,1e-9)).astype(int)))
        frames=[]
        for n in ii:
            im,d=canvas(k,text+f'     •     Update {int(x[n-1]):,}     •     {y[n-1]:.4f}',726,338)
            for j in range(4):
                v=276-j*51
                label(d,(10,v-11),f'{low+(high-low)*j/3:.3f}',15,54,'#ccd9df')
                d.line((70,v,692,v),'#38526b')
            for j in range(5):label(d,(63+152*j,289),str(round(max(x)*j/4)),15,60,'white')
            d.line(pts[:n],fill='#63e1ca',width=3)
            for a,b in pts[:n]:d.ellipse((a-3,b-3,a+3,b+3),'#ffce7c')
            frames.append(frame(im))
        gif(dest,frames,[max(150,3300//len(frames))]*(len(frames)-1)+[1200])
    ph='07 Synthetic pretraining' if 'track_f2' in f.parts or 'track_f' in f.parts else '08 Direct supervision' if 'track_g1' in f.parts else phase(k)
    return [ph,k,text.split('   /')[0],len(ii),dest.name,f.as_posix()]
def probes(f):
    a=np.load(f)
    h=a['hidden']
    dest=O/('gradient_'+f.stem+'.gif')
    ids=np.unique(h[:,3])
    if not dest.exists():
        frames=[]
        for i in np.linspace(1,len(ids),min(len(ids),14),dtype=int):
            im,d=canvas(f.stem,f'Hidden foreground probes   /   {i} of {len(ids)} sampled cameras accumulated',790,434)
            for j,title in enumerate(['Color gradient','Density gradient']):
                x=30+384*j
                label(d,(x,98),title,18,350,'white')
                sub=h[:,3]<=ids[i-1]
                v=np.log10(np.maximum(1e-12,h[sub,4+j]))
                alt=np.log10(np.maximum(1e-12,a['alt'][sub,j]))
                for q,c in [(v,'#ffce7c'),(alt,'#63e1ca')]:
                    hist=np.histogram(np.clip(q,-12,2),bins=28,range=(-12,2))[0]/len(q)
                    d.line([(x+j*12,325-195*float(z)) for j,z in enumerate(hist)],fill=c,width=3)
                label(d,(x,328),'10^-12                  10^-5                   10^2',15,345,'white')
            label(d,(29,363),'Gold   Original ray     /     Teal   Nearby maximum in alternate views',17,730,'#cbe4eb')
            label(d,(29,391),'Bin fractions from 0 to 1. Zero values enter the first bin. Fixed checkpoint.',15,730,'white')
            frames.append(frame(im))
        gif(dest,frames,340)
    return ['02 Unfamiliar angles',f.stem,'Gradient probes',min(len(ids),14),dest.name,f.as_posix()]
if __name__=='__main__':
    logs=[p for d in ['results/metrics','experiments/random_bg/metrics','experiments/row_bias/metrics'] for p in P(d).glob('*.json')]
    logs+=list(E.glob('track_e/1000/*/metrics.json'))
    for d in ['transfer','track_d','track_f','track_f2','track_g1','color_extrapolation/overnight','color_extrapolation/occlusion_phase2']:logs+=list((E/d).glob('*/history.json'))
    with (R/'traces.csv').open('w',newline='') as out:
        w=csv.writer(out)
        for f in E.glob('color_extrapolation/occlusion_phase1/*.npz'):w.writerow(probes(f))
        for i,f in enumerate(logs):
            row=curve(f)
            if row:w.writerow(row)
            if i%100==0:print(i,len(logs),flush=True)
