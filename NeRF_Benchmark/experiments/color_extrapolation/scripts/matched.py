from study import ROOT,Data,Field,SimpleNamespace,acquire,t,np,json
from probe import rotate
import csv
lock=acquire()
rows=[]
for split,last,early in [('newcap_v1',3000,1000),('lego',12000,3000)]:
 tag=f'{split}-hash-128-{last}-206-512'
 a=SimpleNamespace(split=split,width=128,method='hash')
 D=Data(a);field=Field(a,D)
 folder=next((ROOT/'metrics'/tag).glob(f'{last}-orbit-4-*'))
 pts=[];directions=[]
 for p in folder.glob('orbit_0_*/sensitivity.npz'):
  x=np.load(p)['points']; C=np.array(json.loads((p.parent/'record.json').read_text())['camera'])
  pts.append(x);directions.append(x-C[:3,3])
 x=t.tensor(np.concatenate(pts),device='cuda')
 d=t.nn.functional.normalize(t.tensor(np.concatenate(directions),device='cuda',dtype=t.float32),dim=1)
 up=-1 if D.real else 1
 angles=np.arange(0,81,2)
 with t.no_grad():
  for step in [early,last]:
   field.models.load_state_dict(t.load(f'checkpoints/{tag}/{step}.pt',map_location='cpu',weights_only=True))
   pred=[field.models[0](x,rotate(d,-np.radians(e),up)) for e in angles]
   rgb=t.stack([p[0] for p in pred]).cpu().numpy()
   sig=t.stack([p[1] for p in pred]).cpu().numpy().reshape(len(angles),-1)
   amp=np.max(sig,0)/np.maximum(np.min(sig,0),1e-7)
   rows.append(dict(split=split,step=step,n=len(x),mean_rgb_std=np.mean(rgb.std(0)),median_sigma_cv=np.median(sig.std(0)/sig.mean(0).clip(1e-7)),median_sigma_max_min=np.median(amp),mean_rgb_speed=np.linalg.norm(np.gradient(rgb,np.deg2rad(angles),axis=0),axis=-1).mean()))
   print(rows[-1])
with (ROOT/'matched_points.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
