"""Compose recorded training frames. No temporal interpolation."""
from show_archive import *
from matplotlib import colormaps
H=R/'highlights'
H.mkdir(exist_ok=True)
names=dict(gs_rows='Gaussians / upper rows',gs_white='3D Gaussian splatting / white',gs_random='3D Gaussian splatting / random',gs_jitter='Gaussians / random + jitter',nv_white='Instant-NGP CUDA / white',nv_random='Instant-NGP CUDA / random',scratch='PyTorch / from scratch',jitter='PyTorch / direction jitter',P2='Chair + Materials',F6='Designed pair',G3='Direct density',G5='Density + calibration',G3T='Direct + thickness',G5T='Calibrated + thickness',F6T='Pair + thickness',hash='PyTorch hash grid',classic='Classical NeRF',ku='K-Planes field',tu='Tri-MipRF field',ru='Rip-NeRF field',nu='NeuRBF field')
scenes={'newcap_v1':'Newcap V1','lego':'Lego'}
def canvas(title,line,w=1000,h=584):
    im=Image.new('RGB',(w,h),'#101f33')
    d=ImageDraw.Draw(im)
    label(d,(26,13),title,29,w-50,'white')
    label(d,(27,54),line,18,w-50,'#63e1ca')
    return im,d
def place(im,pic,x,y,w,h):
    pic=pic.convert('RGB')
    s=min(w/pic.width,h/pic.height)
    pic=pic.resize((round(pic.width*s),round(pic.height*s)),Image.Resampling.BICUBIC)
    im.paste(pic,(x+(w-pic.width)//2,y+(h-pic.height)//2))
def cell(p,k,key):
    if key in ['points','sigma']:
        a=np.load(p/f'{k}_{key}.npy')
        r=(np.log10(np.clip(a,.01,1000))+2)/5 if key=='sigma' else np.log1p(a)/np.log(21)
        return Image.fromarray(colormaps['inferno'](np.clip(r,0,1),bytes=True)[:,:,:3])
    return Image.open(p/('ref.png' if key=='ref' else f'{k}_{key}.png'))
def compose(scene,tags,title,slug,lower='alpha'):
    ps=[R/(scene+'-'+tag) for tag in tags]
    dst=H/(scene+'_'+slug+'.gif')
    if dst.exists() or not all((p/'result.json').exists() for p in ps):return
    records=[json.loads((p/'result.json').read_text()) for p in ps]
    assert len({r['camera'] for r in records})==1
    frames=[]
    solo=len(tags)==1
    for rows in zip(*(r['history'] for r in records)):
        k=rows[0]['step']
        assert all(r['step']==k for r in rows)
        im,d=canvas(scenes[scene]+'   /   '+title,f'Validation camera {records[0]["camera"]}     •     Update {k:,} of 6,000     •     '+('One training run' if solo else 'Matched updates, different compute costs'))
        if solo:
            p=ps[0]
            extra=next((z for z in ['points','sigma'] if (p/f'{k}_{z}.npy').exists()),None)
            keys=['ref','rgb','error','alpha','depth',extra]
            for j,key in enumerate(keys):
                x=25+319*(j%3);y=95+218*(j//3)
                if key is None:continue
                caption=['Reference','Rendered color','Absolute error × 3','Opacity','Relative depth','Central density slice' if extra=='sigma' else 'Gaussian center weights'][j]
                label(d,(x,y),caption,18,290,'white')
                place(im,cell(p,k,key),x,y+27,298,180)
            line=f"Image quality  {rows[0]['psnr']:.2f} dB     •     Silhouette overlap  {rows[0]['iou']:.3f}"
            if extra=='points':line+=f"     •     {rows[0]['points']:,} centers"
            if extra=='sigma':line+="     •     Log density  0.01 to 1,000"
        else:
            w=950//len(tags)
            for j,(p,tag,r) in enumerate(zip(ps,tags,rows)):
                x=25+w*j
                label(d,(x,91),names[tag],19,w-12,'white')
                for y,key in [(125,'rgb'),(324,lower)]:place(im,cell(p,k,key),x,y,w-10,181)
                label(d,(x,510),f"{r['psnr']:.2f} dB    /    overlap {r['iou']:.3f}",16,w-10,'#63e1ca')
            line='Top   Rendered color        /        Bottom   '+dict(alpha='Opacity',sigma='Central density slice, log scale 0.01 to 1,000',error='Absolute error × 3',depth='Relative depth')[lower]
        label(d,(25,545),line,17,952,'#dae6ef')
        d.rectangle((0,579,999*k/6000,583),'#63e1ca')
        frames.append(frame(im))
    gif(dst,frames,[180]*(len(frames)-1)+[1600])
    im.save(dst.with_suffix('.png'))
    print(dst.name,flush=True)
groups=[
('gs_random gs_rows','Weighting the upper image rows','rows','error'),
('gs_white nv_white','Two ways to reconstruct a scene','baselines','alpha'),
('gs_white gs_random gs_jitter','Background and viewing direction','gaussians','alpha'),
('nv_white nv_random','Changing the background each update','native','error'),
('scratch jitter','Perturbing the color direction','direction','sigma'),
('scratch P2 F6','What transfers to a new object?','transfer','sigma'),
('G3 G3T G5 G5T','Recovering from opaque initialization','recovery','alpha'),
('F6 G3 G5','Image and density supervision','density','sigma'),
('classic hash ku','Comparing spatial representations','fields','error'),
('tu ru nu','Comparing alternative fields','detail','depth')]
def audits():
    out=[]
    for base in ['g_audit','track_g2']:
        for p in sorted((E/base).glob('*')):
            if not p.is_dir():continue
            orig=p.name.endswith('original')
            files=sorted(p.glob('test*.png' if orig else 'v[0-9]*.png'),key=lambda x:int(x.stem[4 if orig else 1:]))
            if len(files)<2:continue
            dest=O/(base+'_'+p.name+'.gif')
            if not dest.exists():
                frames=[]
                for f in files:
                    info=('Held-out source    /    Samples per ray   '+f.stem[4:]) if orig else ('Validation    /    Update   '+f.stem[1:])
                    im,d=canvas(p.name,info,800,319)
                    for i,s in enumerate(['Reference','Mask','Rendered color','Opacity']):label(d,(21+i*190,94),s,17,188,'white')
                    place(im,Image.open(f),20,120,760,190)
                    frames.append(frame(im))
                gif(dest,frames,950 if orig else 550)
            out.append(['09 Grid diagnostics' if base=='g_audit' else '10 Density recovery',p.name,'Sampling' if orig else 'Training frames',len(files),dest.name,p.as_posix()])
    with (R/'diagnostics.csv').open('w',newline='') as f:csv.writer(f).writerows(out)
if __name__=='__main__':
    audits()
    for scene in scenes:
        for tags,title,slug,lower in groups:compose(scene,tags.split(),title,slug,lower)
        for tag,title in names.items():compose(scene,[tag],title,'run_'+tag)
