"""Repeat existing source objectives in a separate folder, adding validation and density captures."""
import run_g as g, learning as l
from show_motion import *
from show_train import marks
import random
b,t=g.b,g.t
A=R/'source_repeats'
A.mkdir(exist_ok=True)
g.root=A
titles=dict(G1='Solid interior',G2='Surface shell',G3='Shell and interior',G4='Occupancy',G5='Image calibration after hybrid training',F6='Images of the designed pair',P2='Images of Chair and Materials')
@t.no_grad()
def capture(s,j,k):
    p=base/str(j);p.mkdir(exist_ok=True)
    D,m=s.D,s.model
    rgb,op,z=s.render(D.C[D.ids['val'][0]])
    for suffix,x in [('rgb',rgb),('alpha',op)]:b.score.png(p/f'{k}_{suffix}.png',x.cpu().numpy())
    y,x=t.meshgrid(*[t.arange(128,device='cuda')]*2,indexing='ij')
    pts=D.mid+t.stack([x-63.5,x*0,63.5-y],-1).float().reshape(-1,3)*m.axis/128/m.net.norm_scale
    np.save(p/f'{k}_sigma.npy',(m.sigma(pts)/m.net.norm_scale).reshape(128,128).cpu().numpy())
def movie(tag):
    dest=H/('source_'+tag+'.gif')
    frames=[]
    for k in sorted(int(f.name.split('_')[0]) for f in (base/'0').glob('*_rgb.png')):
        im,d=canvas('Pretraining   /   '+titles[tag],f'Update {k:,}     •     Source validation views and normalized density sections',960,640)
        for j,title in enumerate(['Chair','Materials'] if tag=='P2' else ['Mechanical object','Reflective object']):
            y=90+j*265
            for i,(key,suffix) in enumerate(zip(['rgb','alpha','sigma'],[title,'Opacity','Density slice'])):
                x=25+i*310
                label(d,(x,y),suffix,18,284,'white')
                place(im,cell(base/str(j),k,key),x,y+27,285,219)
        label(d,(25,610),'Density uses a fixed logarithmic scale from 0.01 to 1,000. Both objects share one decoder.',16,900,'#9ee4db')
        frames.append(frame(im))
    gif(dest,frames,[200]*(len(frames)-1)+[1400])
    im.save(dest.with_suffix('.png'))
orig_scene=b.Scene
orig_update=g.update
def scene(*a):
    s=orig_scene(*a);ss.append(s);return s
def update(*args):
    global step
    orig_update(*args)
    step+=1
    if step in targets:
        with t.random.fork_rng(devices=[0]):
            for j,s in enumerate(ss):capture(s,j,step)
def source(s,sources,bank,fresh,folder,k,kind):
    if k not in targets:return
    old=s.D
    current=l.snapshot(s.model,True)
    with t.random.fork_rng(devices=[0]):
        for j,D in enumerate(sources):
            l.bind_source(s,D)
            l.restore(s.model,bank.get(j,fresh))
            capture(s,j,k)
    l.bind_source(s,old);l.restore(s.model,current)
if __name__=='__main__':
    lock=b.acquire()
    g.update=update;b.Scene=scene
    banks=None
    for tag in titles:
        base=A/tag;base.mkdir(exist_ok=True)
        if (H/('source_'+tag+'.gif')).exists():continue
        print(tag,flush=True)
        targets=([1,2,4,6,8,10,15,20,30,40,50,60,75,90,100,125,150,175,200,225,250,275,300] if tag=='G5' else [k for k in marks if k<=3000])
        if tag.startswith('G'):
            if banks is None:banks=[g.pool(k) for k in ['geometry','appearance']]
            step=0;ss=[]
            g.train(tag,banks,'G3' if tag=='G5' else None)
        else:
            l.INTERVAL=1;l.source_frames=source
            a=g.args('newcap_v1',206)
            a.kind='P2'
            a.sources=['chair','materials'] if tag=='P2' else ['f_geometry','f_appearance']
            ds=[b.dataset(a,k) for k in a.sources]
            for j,D in enumerate(ds):D.trace=base/f'{j}.jsonl'
            b.reset(206)
            l.pretrain(a,'P2',ds,base,b.checkpoint,b.guard)
        movie(tag)
