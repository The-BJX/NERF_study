"""Make camera sweeps from archived outputs, never interpolate training history."""
from pathlib import Path as P
import csv,json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
E=P('experiments')
R=E/'showcase'
O=R/'gallery'
O.mkdir(exist_ok=True,parents=True)
@lru_cache(None)
def font(n):return ImageFont.truetype('segoeuib.ttf',n)
def label(d,xy,msg,size=17,width=600,col='#122C43'):
    while size>10 and font(size).getlength(msg)>width:size-=1
    d.text(xy,msg,fill=col,font=font(size))
def frame(im):
    return im.quantize(256,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE)
def gif(dst,frames,delay=145):
    tmp=dst.with_suffix('.part')
    frames[0].save(tmp,format='GIF',save_all=True,append_images=frames[1:],duration=delay,loop=0,optimize=False,disposal=2)
    with Image.open(tmp) as a:assert a.n_frames==len(frames),(dst,a.n_frames,len(frames))
    tmp.replace(dst)
def phase(k):
    if k.startswith('showcase_'):return '11 Extended comparisons'
    if k.startswith('track_f'):return '07 Synthetic pretraining'
    if k.startswith('track_g'):return '08 Direct supervision'
    if k.startswith('tracks-S'):return '03 Hidden density'
    if k.startswith('tracks-'):return '04 Transfer learning'
    if k.startswith('D-'):return '05 Residual adaptation'
    if k.startswith('E'):return '06 Continual learning'
    if k.startswith(('ce3','occ2')) or '-row-' in k or 'holdout' in k:return '02 Unfamiliar angles'
    if 'randbg' in k:return '01 Background'
    return '00 Benchmark'
def sweep(p):
    k=p.name
    early='color_extrapolation' in p.parts
    if early:k=p.parent.name+' / '+p.name
    ids=sorted(int(f.name) for f in p.iterdir() if f.name.isdigit() and f.is_dir())
    if not ids:return None
    views=[ids[i] for i in np.linspace(0,len(ids)-1,min(16,len(ids)),dtype=int)]
    dst=O/(hashlib.sha256(str(p).encode()).hexdigest()[:16]+'.gif')
    if not dst.exists():
        frames=[]
        for v in views:
            path=p/str(v)
            files=['gt','baseline','opacity','depth'] if early else ['gt','rgb','alpha','error']
            panels=[Image.open(path/(s+'.png')).convert('RGB') for s in files]
            if not early: panels[-1]=panels[-1].point(lambda x:min(x*3,255))
            im=Image.new('RGB',(640,275),'#eef3f4');d=ImageDraw.Draw(im)
            label(d,(14,5),k,16,610)
            label(d,(14,30),f'Held-out camera {v}    /    Fixed checkpoint',15,col='#00796F')
            for j,(pic,title) in enumerate(zip(panels,['Reference','Prediction','Opacity','Depth' if early else 'Error × 3'])):
                x=10+j*157
                label(d,(x+4,56),title,16)
                pic.thumbnail((151,180))
                im.paste(pic,(x+(151-pic.width)//2,80+(180-pic.height)//2))
            d.rectangle((10,265,10+618*(len(frames)+1)/len(views),268),'#00796F')
            frames.append(frame(im))
        gif(dst,frames,190)
    return [phase(k),k,'Camera sweep',len(views),dst.name,p.as_posix()]
def snapshot(p):
    files=sorted(x for x in p.glob('*.png') if x.stem.isdigit())
    if len(files)<2:return
    key=p.parents[1].name+' / '+p.name
    dest=O/('train_'+hashlib.sha256(str(p).encode()).hexdigest()[:16]+'.gif')
    if not dest.exists():
        frames=[]
        for x in files:
            im=Image.new('RGB',(440,394),'#eef3f4');d=ImageDraw.Draw(im)
            label(d,(15,8),key,19,405)
            label(d,(15,39),f'Validation    /    Update {int(x.stem):,}',18,col='#00796F')
            a=Image.open(x).convert('RGB');a=a.resize((256,2*a.height))
            im.paste(a,(92,68+(308-a.height)//2))
            d.rectangle((10,382,10+420*int(x.stem)/int(files[-1].stem),386),'#00796F')
            frames.append(frame(im))
        gif(dest,frames,max(85,4200//len(files)))
    return ['07 Synthetic pretraining',key,'Training frames',len(files),dest.name,p.as_posix()]
if __name__=='__main__':
    dirs=[x for x in P('results/images').iterdir() if x.is_dir() and not x.name.startswith('showcase_')]
    dirs+=list((E/'color_extrapolation/metrics').glob('*/*-test-*'))
    shots=[f.parent for f in E.glob('track_f*/**/snapshots/*/camera.json')]
    with ProcessPoolExecutor(3) as ex:
        with (R/'archive.csv').open('w',newline='') as out:
            w=csv.writer(out)
            for func,ps in [(sweep,dirs),(snapshot,shots)]:
                for i,r in enumerate(ex.map(func,ps)):
                    if r:w.writerow(r)
                    if i%50==0:print(i,len(ps),flush=True);out.flush()
