"""AI206 overnight study. Launch from NeRF_Benchmark."""
from study import ROOT, Data, Field, t, np, render_rays, holdout, write, acquire, sync, restricted
from probe import angular_penalty,rotate,elevation
import background,score
from pathlib import Path as P
from types import SimpleNamespace as NS
import time,datetime,random,json,sys,shutil,psutil,hashlib,traceback
root=ROOT/'occlusion_phase2'
def guard():
 if shutil.disk_usage('.').free<8*2**30 or psutil.virtual_memory().available<700*2**20:raise RuntimeError('resource guard')
def query(net,x,d,v):
 if v=='A':return net(x,d)
 if v in ('B','BM'):return restricted(net,x,d,'constant',1)
 if v=='FM':return restricted(net,x,d,'independent',1)
 if v in ('E','R','J','H','M','Q','P'):return restricted(net,x,d,'spatial',1)
 raise ValueError(v)
class Model(Field):
 def __init__(self,a,D):
  super().__init__(a,D)
  self.center=t.tensor(D.m['target'],dtype=D.C.dtype,device=D.C.device)
  self.ref=elevation(self.center-D.C[D.ids['train'],:3,3],1).median()
 def call(self,o,d,n,f,fit,bg=(1.,1.,1.)):
  last=[]
  if self.a.variant=='P':
   shift=self.ref-elevation(self.center-o[0],1)
  def fn(x,d):
   if self.a.variant=='P':
    d=rotate(d,(elevation(d,1)+shift).clamp(-np.pi/2,np.pi/2),1)
   if self.a.variant=='Q':
    d=rotate(d,self.ref,1)
   if fit and self.a.variant in ('J','H'):
    # Physical rays are unchanged. Only the color path uses this angle.
    d=rotate(d,(elevation(d,1)+self.offset).clamp(-np.pi/2,np.pi/2),1)
   c,s=query(self.models[0],x,d,self.a.variant)
   if fit:last[:]=[(x,d,c,s)]
   return c,s
  out=render_rays(fn,o,d,n,f,32,16,fit,bg=bg)
  if fit:self.last=last[0]
  return out
from unittest.mock import patch
volume=render_rays.__globals__
integrate=volume['integrate']
pdf=volume['sample_pdf']
cases='atten density selective color both dropout explore explore_density auxiliary'.split()

@t.no_grad()
def evidence(M,i,x,k):
 D=M.D
 votes=x.new_zeros(x.shape[:2])
 for j in random.Random(k).sample([a for a in D.ids['train'] if a!=i],3):
  C=D.C[j]
  q=(x-C[:3,3])@C[:3,:3]@D.K.T
  u,v=(q[...,:2]/q[...,2:]).floor().long().unbind(-1)
  pix=(v*D.w+u).clamp(0,D.w*D.h-1)
  valid=(q[...,2]>0)&(u>=0)&(v>=0)&(u<D.w)&(v<D.h)&(D.image(j,'train')[1].flatten()[pix]>.5)
  # Test one candidate per ray in three independent training cameras.
  o,d,n,f=M.rays(C,pix.flatten())
  out=M.call(o,d,n,f,False)
  depth=out['depth']/out['acc'].flatten().clamp_min(.01)
  votes+=valid & (out['acc'].reshape_as(votes)>.8) & ((depth.reshape_as(votes)-(x-C[:3,3]).norm(dim=-1)).abs()<.04*D.rad)
 return votes

def intervention(M,i,ix,bg,k,case):
 rays=M.rays(M.D.C[i],ix)
 scale=M.a.steps//3000
 active=any(0<=k-a*scale<50*scale for a in (1000,1500,2000))
 if not active:return M.call(*rays,True,bg)
 saved={}
 def record(*args,**kwargs):
  saved['args']=args
  return integrate(*args,**kwargs)
 def explore(bins,weights,*args,**kwargs):
  uniform=bins.diff().clamp_min(0)
  if uniform.shape!=weights.shape:uniform=t.ones_like(weights)
  return pdf(bins,.7*weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)+.3*uniform/uniform.sum(-1,keepdim=True).clamp_min(1e-8),*args,**kwargs)
 with patch.dict(volume,integrate=record,sample_pdf=explore if case.startswith('explore') else pdf):
  out=M.call(*rays,True,bg)
 _,o,d,z,_=saved['args']
 x,_,c,s=M.last
 with t.no_grad():
  alpha=1-(-s.reshape_as(z)*z.diff(append=z[:,-1:])).exp()
  T=t.cat([t.ones_like(z[:,:1]),1-alpha+1e-10],1).cumprod(1)[:,:-1]
  assert t.allclose(out['weights'],T*alpha)
  gain=(T+1e-8).rsqrt().clamp(1,10)
  if case=='selective':
   # One occupied, occluded candidate per ray. Require cross-view agreement.
   col=(alpha*(1-T)*(T<.5)).argmax(1,keepdim=True)
   loc=z.gather(1,col)
   votes=evidence(M,i,o[:,None]+loc[...,None]*d[:,None],k)
   uncertainty=1-out['weights'].detach().amax(1,keepdim=True)
   gain=1+(gain-1)*uncertainty*(votes/3)*((z-loc).abs()<.04*M.D.rad)*(T<.5)
 if case in ('density','both','selective','explore_density'):
  s.register_hook(lambda g:g*gain.reshape_as(g))
 if case in ('color','both'):
  c.register_hook(lambda g:g*gain.reshape(-1,1))
 if case in ('atten','auxiliary','dropout'):
  factor=.5
  if case=='dropout':
   peak=z.gather(1,out['weights'].argmax(1,keepdim=True))
   rng=t.Generator(device=z.device).manual_seed(k)
   block=(t.rand(peak.shape,generator=rng,device=z.device)<.1)&((z-peak).abs()<.04*M.D.rad)
   factor=(1-.75*block.float()).reshape_as(s)
  alt=integrate(lambda *_:(c,s*factor),o,d,z,bg,last_dist=0.)
  out['aux' if case=='auxiliary' else 'rgb']=alt['rgb']
 return out

def fit(split,case,steps):
 v,rand,seed='H',1,206
 tag=f'occ2-{split}-{case}-{seed}-{steps}'
 dest=root/tag
 dest.mkdir(parents=True,exist_ok=True)
 if (dest/'result.json').exists():return
 guard()
 start=sync()
 t.manual_seed(seed);np.random.seed(seed);rng=random.Random(seed)
 a=NS(method='hash',split=split,width=128,steps=steps,batch=512,chunk=2048,seed=seed,variant=v,random_bg=rand,case=case)
 D=Data(a);holdout(D);D.trace=dest/'frames.jsonl'
 base=json.loads((ROOT/'overnight'/f'ce3-{split}-H-1-206-{steps}'/'result.json').read_text())
 assert base['ids']==D.ids and base['archive']==D.m['sha256']
 M=Model(a,D);net=M.models[0]
 meta=dict(id=tag,config=vars(a),ids=D.ids,archive=D.m['sha256'],command=sys.argv,source=hashlib.sha256(P(__file__).read_bytes()).hexdigest())
 write(dest/'config.json',meta)
 ck=dest/'resume.pt'
 h=[];first=0
 if ck.exists():
  z=t.load(ck,map_location='cpu',weights_only=False)
  assert z['cfg']==vars(a) and z['ids']==D.ids
  M.restore(z['state']);rng.setstate(z['rng']);t.cuda.set_rng_state(z['cuda']);h=z['history'];first=z['k']
 t.cuda.reset_peak_memory_stats()
 for k in range(first+1,steps+1):
  for g,rate in zip(M.opt.param_groups,M.rates):g['lr']=rate*.1**((k-1)/steps)
  i=rng.choice(D.ids['train']);gt,mask=D.image(i,'train')
  fg=t.where(mask.flatten()>.5)[0]
  ix=t.cat((fg[t.randint(len(fg),(256,),device='cuda')],t.randint(D.w*D.h,(256,),device='cuda')))
  target=gt.reshape(-1,3)[ix];bg=(1.,1.,1.)
  if rand:
   bg=target.new_tensor(background.color(seed,k));target=background.compose(target,mask.flatten()[ix],bg)
  M.offset=random.Random(f'jitter:{seed}:{k}').uniform(-np.pi/12,np.pi/12)
  out=intervention(M,i,ix,bg,k,case)
  loss=(out['rgb']-target).square().mean()
  if v in ('H','M','P','Q','BM','FM'):
   loss=loss+.1*(out['acc'].flatten()-mask.flatten()[ix]).square().mean()
  if 'aux' in out:loss=loss+.05*(out['aux']-target).square().mean()
  if not t.isfinite(loss):raise ValueError('nonfinite loss')
  M.opt.zero_grad(set_to_none=True);loss.backward();M.opt.step()
  if k%100==0:
   guard();h.append(dict(step=k,loss=loss.item(),free=shutil.disk_usage('.').free/2**30,ram=psutil.virtual_memory().available/2**30))
  if k in (100,1000,3000,6000,steps):
   with t.no_grad():
    h[-1]['val_psnr']=float(np.mean([float(-10*(M.render(D.C[j])[0]-D.image(j,'val')[0]).square().mean().log10()) for j in D.ids['val']]))
   t.save(dict(state=M.state(),rng=rng.getstate(),cuda=t.cuda.get_rng_state(),history=h,k=k,cfg=vars(a),ids=D.ids),dest/'next.tmp')
   (dest/'next.tmp').replace(ck);write(dest/'history.json',h)
   print(tag,k,h[-1]['val_psnr'],flush=True)
 meta.update(history=h,seconds=sync()-start,peak=t.cuda.max_memory_allocated()/2**20)
 t.save(M.models.state_dict(),dest/'weights.pt')
 score.evaluate(D,M,meta)
 assert [z['id'] for z in meta['views']]==[D.frames[i]['id'] for i in D.ids['test']]
 write(dest/'result.json',meta)
 print(tag,meta['metrics'],flush=True)
if __name__=='__main__':
 lock=acquire()
 root.mkdir(exist_ok=True)
 for split in sys.argv[1:]:
  for steps in [3000,12000]:
   for case in cases:
    guard()
    print('begin',split,steps,case,flush=True)
    try:fit(split,case,steps)
    except Exception:
     traceback.print_exc()
     with (root/'failures.log').open('a') as f:traceback.print_exc(file=f)
