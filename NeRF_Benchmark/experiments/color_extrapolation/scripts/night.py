"""AI206 overnight study. Launch from NeRF_Benchmark."""
from study import ROOT, Data, Field, t, np, render_rays, holdout, write, acquire, sync, restricted
from probe import angular_penalty,rotate,elevation
import background,score
from pathlib import Path as P
from types import SimpleNamespace as NS
import time,datetime,random,json,sys,shutil,psutil,hashlib,traceback
root=ROOT/'overnight'
def guard():
 if shutil.disk_usage('.').free<8*2**30 or psutil.virtual_memory().available<700*2**20:raise RuntimeError('resource guard')
 if datetime.datetime.now()>=datetime.datetime(2026,12,20,9,27) and '--replay' not in sys.argv:raise RuntimeError('deadline')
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
   if fit:last[:]=[(x,d,c)]
   return c,s
  out=render_rays(fn,o,d,n,f,32,16,fit,bg=bg)
  if fit:self.last=last[0]
  return out
def fit(split,v,rand,seed,steps):
 tag=f'ce3-{split}-{v}-{rand}-{seed}-{steps}'
 dest=root/tag
 dest.mkdir(parents=True,exist_ok=True)
 if (dest/'result.json').exists():return
 guard()
 start=sync()
 t.manual_seed(seed);np.random.seed(seed);rng=random.Random(seed)
 a=NS(method='hash',split=split,width=128,steps=steps,batch=512,chunk=2048,seed=seed,variant=v,random_bg=rand)
 D=Data(a);holdout(D);D.trace=dest/'frames.jsonl'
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
  out=M.call(*M.rays(D.C[i],ix),True,bg)
  loss=(out['rgb']-target).square().mean()
  if v in ('H','M','P','Q','BM','FM'):
   loss=loss+.1*(out['acc'].flatten()-mask.flatten()[ix]).square().mean()
  x,d,c=M.last
  if v=='R':loss=loss+.01*angular_penalty(net,x,d,c,out['weights'],-1 if D.real else 1,-1 if split=='newcap_v2' else 1)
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
 for split in sys.argv[1].split(','):
  for seed in map(int,sys.argv[3].split(',')):
   for case in sys.argv[2].split(','):
    guard()
    try:fit(split,case[:-1],int(case[-1]),seed,int(sys.argv[4]))
    except Exception:
     with (root/'failures.log').open('a') as f:traceback.print_exc(file=f)
     raise
