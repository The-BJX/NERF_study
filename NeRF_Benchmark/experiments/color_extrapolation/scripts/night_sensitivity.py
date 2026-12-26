from night import *
from probe import rotate,elevation
import csv
lock=acquire()
def collect(split):
 ids=list(root.glob('ce3-'+split+'-*/result.json'))
 samples=[]
 for p in ids:
  r=json.loads(p.read_text());c=r['config']
  if c['seed']!=206 or c['variant']!='A' or c['steps']!=3000:continue
  D=Data(NS(**c));M=Model(NS(**c),D)
  M.models.load_state_dict(t.load(p.parent/'weights.pt',weights_only=True))
  for j in D.ids['train'][::max(1,len(D.ids['train'])//6)][:6]:
   o,d,n,f=M.rays(D.C[j]);mask=D.image(j,'train')[1].flatten()
   ix=t.where(mask>.8)[0][::5][:512]
   rgb=M.call(o[ix],d[ix],n[ix],f[ix],False)
   keep=rgb['acc'].flatten()>.8
   z=rgb['depth']/rgb['acc'].flatten().clamp_min(.01)
   samples.append((o[ix][keep]+d[ix][keep]*z[keep,None], d[ix][keep],o[ix][keep]))
 x,d,o=[t.cat(z) for z in zip(*samples)]
 print(split,len(x),flush=True)
 up=-1 if D.real else 1
 output=[]
 for p in ids:
  r=json.loads(p.read_text());c=r['config'];v=c['variant']
  if c['seed']!=206:continue
  M=Model(NS(**c),D)
  M.models.load_state_dict(t.load(p.parent/'weights.pt',weights_only=True))
  cs=[];ss=[]
  for deg in range(0,81,4):
   ray=rotate(d,-np.deg2rad(deg),up)
   if v=='Q':ray=rotate(d,M.ref,1)
   if v=='P':
    # Move the hypothetical camera along the swept ray at fixed point range.
    cam=x-ray*(x-o).norm(dim=-1,keepdim=True)
    shift=M.ref-elevation(M.center-cam,1)
    ray=rotate(ray,(elevation(ray,1)+shift).clamp(-np.pi/2,np.pi/2),1)
   col,sig=query(M.models[0],x,ray,v)
   cs.append(col);ss.append(sig)
  col=t.stack(cs);sig=t.stack(ss)
  if v not in ['A','B','BM']:assert (sig.max(0).values-sig.min(0).values).abs().max()==0
  output.append(dict(split=split,case=v+str(c['random_bg']),steps=c['steps'],n=len(x),
   rgb_std=col.std(0,unbiased=False).mean().item(),density_cv=(sig.std(0,unbiased=False)/sig.mean(0).clamp_min(1e-6)).median().item()))
 return output
with t.no_grad():
 rows=sum([collect(s) for s in ['newcap_v1','newcap_v2','lego_high']],[])
with (root/'sensitivity.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
