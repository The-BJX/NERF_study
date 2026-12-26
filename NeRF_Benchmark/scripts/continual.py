"""Sequential P2 adaptation. Run from NeRF_Benchmark."""
from pathlib import Path
import sys,json,random,hashlib,csv
sys.path.insert(0,'scripts/transfer')
import torch as t
from torch.nn import functional as F
from tracks import dataset,reset,guard,checkpoint,records,Scene,restore,snapshot,batch,update,optim,sync,write,acquire
import background,score
from run import render_rays
from types import SimpleNamespace as NS

lock=acquire()
a=NS(width=128,batch=512,chunk=2048,seed=206,steps=int(sys.argv[1]))
root=Path('experiments/track_e')/str(a.steps)
root.mkdir(parents=True,exist_ok=True)
src=Path('experiments/transfer/shared/d3e84a76e879c1b3/initial.pt')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='41b3f208a9432170c80256919697077f5c61337bc337971bdd7509501bcce40a'
origin=t.load(src,map_location='cpu',weights_only=True)['weights']
data={}
def scene(name):
 reset(a.seed)
 if name not in data:data[name]=dataset(a,name)
 return Scene(a,data[name],'P2')

def logits(m,h,d):
 g=m.net.head_density(m.hidden(h,h.new_tensor([1.,0.,0.]).expand_as(d)))
 c=m.net.head_color(m.hidden(h,d))
 return c,(F.softplus(g)/128).log1p()

@t.no_grad()
def archive(s):
 D,m=s.D,s.model
 bank=[]
 for i in random.Random(17).sample(D.ids['train'],16):
  mask=D.image(i,'train')[1].flatten()
  fg=t.where(mask>.5)[0];bg=t.where(mask<.01)[0]
  ix=t.cat([fg[t.randint(len(fg),(192,),device='cuda')],bg[t.randint(len(bg),(64,),device='cuda')]])
  rays=s.rays(D.C[i],ix)
  def field(x,d):
   nonlocal points
   points=x.view(256,-1,3)
   return m(x,d)
  points=None
  w=render_rays(field,*rays,32,16,False)['weights']
  idx=t.multinomial(w+1e-8,1).flatten()
  idx[128:192]=(w[128:192].argmax(1)+t.randint(-2,3,(64,),device='cuda')).clamp(0,w.shape[1]-1)
  idx[192:]=t.randint(w.shape[1],(64,),device='cuda')
  x=points[t.arange(256),idx]
  x[-26:]=D.lo+t.rand_like(x[-26:])*(D.hi-D.lo)
  h=m.features(x);d=rays[1]*m.axis
  bank.append(t.cat((h,d,*logits(m,h,d)),1))
 return t.cat(bank).detach()

def replay(m,b):
 h,d,c,g=b.split([16,3,3,1],1)
 l,u=logits(m,h,d)
 return (l.sigmoid()-c.sigmoid()).square().mean()+.001*(l-c).square().mean()+(u-g).square().mean()

@t.no_grad()
def val(s):
 D=s.D
 return sum(float(-10*(s.render(D.C[i])[0]-D.image(i,'val')[0]).square().mean().clamp_min(1e-10).log10()) for i in D.ids['val'][:4])/4

def train(name,theta,old,mode,folder):
 path=folder/'fit.pt'
 s=scene(name);m=s.model
 if path.exists():
  z=t.load(path,map_location='cpu',weights_only=True)
  m.load_state_dict(z['model'])
  return s,z['bank'].cuda(),z['history']
 restore(m,theta)
 opt=optim(m,.01,0 if mode==0 else .0001)
 anchor={n:v.cuda() for n,v in theta.items()}
 mem=t.stack([b for _,b in old.values()]) if old and mode>=3 else None
 gen=t.Generator(device='cuda').manual_seed(419)
 hist=[dict(step=0,val=val(s),seconds=0.)]
 elapsed=0;start=sync()
 for k in range(1,a.steps+1):
  for group in opt.param_groups:group['lr']=group['base']*.1**((k-1)/a.steps)
  loss,i=batch(s,s.D.ids['train'],k,False)
  if mode:
   loss=loss+.001*sum((p-anchor[n]).square().mean() for n,p in m.named_parameters() if n in anchor)
  if mem is not None:
   b=mem[t.arange(256,device='cuda')%len(mem),t.randint(4096,(256,),device='cuda',generator=gen)]
   loss=loss+replay(m,b)
  update(loss,opt)
  if k in (100,300,1000,a.steps):
   elapsed+=sync()-start
   hist.append(dict(step=k,val=val(s),seconds=elapsed,loss=loss.item()))
   start=sync()
 bank=archive(s)
 assert bank.shape==(4096,23) and t.isfinite(bank).all()
 checkpoint(path,dict(model=m.state_dict(),bank=bank,history=hist,**records(s.D)))
 return s,bank,hist

def interpolate(x,y,b):
 return {n:t.lerp(x[n],y[n],b) for n in x}

@t.no_grad()
def assess(s,theta):
 restore(s.model,theta)
 scores=[]
 for i in s.D.ids['test']:
  gt,mask=s.D.image(i,'test')
  rgb,acc,_=s.render(s.D.C[i])
  fg=mask>.5;pred=acc>.5
  e=(rgb-gt).square()
  scores.append(t.stack([-10*e[fg].mean().log10(),-10*e.mean().log10(),(pred&fg).sum()/(pred|fg).sum()]))
 return t.stack(scores).mean(0).tolist()

rows=[]
def run(mode,chain):
 old={};theta=origin
 for j,name in enumerate(chain):
  key='-'.join(chain[:j+1])
  folder=root/f'E{mode}-{key}'
  folder.mkdir(exist_ok=True)
  out=folder/'metrics.json'
  if out.exists():
   z=t.load(folder/'accepted.pt',map_location='cpu',weights_only=True)
   theta=z['theta']
   s,bank,h=train(name,theta,old,mode,folder)
   old[name]=(s,bank)
   rows.append(json.loads(out.read_text()))
   continue
  print(folder,flush=True);guard()
  s,bank,h=train(name,theta,old,mode,folder)
  work=snapshot(s.model,False)
  choices=[]
  if mode==4:
   for b in [0.,.25,.5,1.]:
    candidate=interpolate(theta,work,b)
    checks=[]
    for prev,mem in old.values():
     restore(prev.model,candidate)
     checks.append((val(prev),float(replay(prev.model,mem).detach())))
    restore(s.model,candidate)
    choices.append((b,val(s),checks))
   safe=[r for r in choices if all(v>=v0-.1 and drift<=d0+.0001 for (v,drift),(v0,d0) in zip(r[2],choices[0][2]))]
   alpha=max(safe,key=lambda r:r[1])[0]
  else:alpha=float(mode>=2)
  theta=interpolate(theta,work,alpha)
  checkpoint(folder/'accepted.pt',dict(theta=theta))
  # Predictions below never participate in adaptation or gating.
  quality=assess(s,work)
  old[name]=(s,bank)
  matrix={k:assess(prev,theta) for k,(prev,_) in old.items()}
  rec=dict(mode=mode,chain=key,alpha=alpha,choices=choices,history=h,quality=quality,matrix=matrix)
  write(out,rec);rows.append(rec)
  print(quality,alpha,flush=True)

for mode in range(5):
 for chain in [('lego','newcap_v1'),('pos3b','lego','newcap_v1'),('lego','pos3b','newcap_v1'),('pos3b','lego','newcap_v2'),('lego','pos3b','newcap_v2')]:
  run(mode,chain)
