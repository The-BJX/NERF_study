"""Deterministic procedural solids. CPU sphere tracing, OpenCV cameras."""
import hashlib,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image

def sdf(p,kind,labels=False):
    x,y,z=p.T
    r=np.hypot(x,y)
    if kind=='appearance':
        return (np.sqrt(x*x+y*y+(z*.88)**2)-.86+.06*np.cos(9*z))*.72
    def box(a,b,c):
        return np.maximum(np.maximum(a,b),c)
    base=np.maximum(r-.88,abs(z+.67)-.1)
    plate=box(abs(x)-.61,abs(y-.16)-.07,abs(z+.14)-.49)
    holes=np.hypot((x+.15)%.3-.15,(z+.15)%.3-.15)-.093
    arch=np.hypot(np.hypot(x,z-.34)-.54,y-.16)-.085
    fins=box(abs(x+.43)-.27,abs(y+.17)-.28,
             np.maximum(abs(z+.19)-.35,abs((z+.09)%.18-.09)-.032))
    rods=np.maximum(np.minimum(abs(x-.31),abs(x-.58))**2+(y+.34)**2,0)**.5-.045
    rods=np.maximum(rods,abs(z+.12)-.49)
    ball=np.sqrt((x-.44)**2+(y+.34)**2+(z-.38)**2)-.225
    taper=np.maximum((np.hypot(x+.24,y-.53)+.18*z-.14)*.98,abs(z+.05)-.55)
    fields=[base,np.maximum(plate,-holes),arch,fins,rods,ball,taper]
    return np.argmin(fields,0) if labels else np.minimum.reduce(fields)

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)

def render(job):
    kind,i,C=job
    root=Path('datasets/processed/f_'+kind)
    C=np.array(C,dtype='f')
    y,x=np.indices((256,256),dtype='f').reshape(2,-1)
    d=unit(np.stack([(x-127.5)/355.55556,(y-127.5)/355.55556,np.ones_like(x)],1)@C[:3,:3].T)
    o=C[:3,3]
    depth=np.full(len(d),2.7,dtype='f')
    active=np.arange(len(d))
    hit=np.zeros(len(d),bool)
    for _ in range(110):
        if not len(active): break
        s=sdf(o+d[active]*depth[active,None],kind)
        depth[active]+=s
        hit[active[s<.00025]]=True
        active=active[(s>=.00025)&(depth[active]<5.25)]
    p=o+d[hit]*depth[hit,None]
    n=unit(np.stack([sdf(p+e,kind)-sdf(p-e,kind) for e in np.eye(3)*.0004],1))
    light=unit(np.array([.55,-.7,1.]))
    shade=.45+.55*np.maximum(n@light,0)[:,None]
    if kind=='geometry':
        rgb=np.array([[.23,.4,.52],[.8,.65,.4],[.22,.68,.66],[.74,.37,.21],
                      [.81,.72,.51],[.87,.29,.21],[.43,.65,.54]])[sdf(p,kind,True)]*shade
    else:
        x,y,z=p.T
        u=np.arctan2(y,x)
        band=np.clip(((z+1)*4).astype(int),0,7)
        col=np.array([[.1,.11,.17],[.94,.68,.21],[.14,.5,.7],[.98,.96,.85],
                      [.9,.23,.14],[.11,.71,.56],[.36,.12,.57],[.95,.66,.23]])[band]
        col[band==2]*=(.55+.45*np.cos(20*u+6*z))[band==2,None]
        col[band==3]*=np.where(np.sin(12*u)*np.sin(48*z)>0,1,.19)[band==3,None]
        col[band==4]*=(.68+.32*np.sin(8*x+np.cos(14*y)+15*z))[band==4,None]
        col[band==5]*=(.68+.32*x)[band==5,None]
        spec=np.maximum((unit(light-d[hit])*n).sum(1),0)**np.array([12,55,30,1,1,16,72,9])[band]
        rgb=col*shade+(.88*spec*np.isin(band,[0,1,2,5,6,7]))[:,None]
    im=np.ones((len(d),3))
    im[hit]=rgb.clip(0,1)
    def down(a):
        return a.reshape(128,2,128,2,-1).mean((1,3)).squeeze()
    mask=down(hit)
    assert .03<mask.mean()<.85 and not mask[[0,-1]].any() and not mask[:,[0,-1]].any()
    for a,key in [(down(im),'rgb'),(mask,'mask')]:
        Image.fromarray((255*a).round().astype('uint8')).save(root/f'{key}{i}.png')
    return float(mask.mean())

if __name__=='__main__':
    ref=json.loads(Path('datasets/processed/chair/meta.json').read_text())
    with ProcessPoolExecutor(5) as pool:
        for kind in ['geometry','appearance']:
            start=time.time()
            name='f_'+kind
            root=Path('datasets/processed')/name
            root.mkdir(exist_ok=True)
            frames=[]
            split=dict(dataset=name,train=[],val=[],test=[])
            for f in ref['frames']:
                role=f['split']
                if role!='train' and len(split[role])>=4: continue
                i=len(frames)
                split[role].append(dict(index=i))
                frames.append(dict(id=f'{name}/{i}',file=f'rgb{i}.png',mask=f'mask{i}.png',
                                   c2w=f['c2w'],split=role,elevation=f['elevation']))
            digest=hashlib.sha256()
            for f,v in zip(frames,pool.map(render,[(kind,i,f['c2w']) for i,f in enumerate(frames)])):
                f['foreground']=v
                for key in ['file','mask']: digest.update((root/f[key]).read_bytes())
            meta=dict(ref,name=name,width=128,height=128,cx=64,cy=64,fx=128/.72,fy=128/.72,
                      frames=frames,sha256=digest.hexdigest())
            (root/'meta.json').write_text(json.dumps(meta))
            Path('datasets/splits',name+'.json').write_text(json.dumps(split))
            print(name,len(frames),time.time()-start)
