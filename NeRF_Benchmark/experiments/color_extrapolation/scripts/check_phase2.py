from study import ROOT,Data,Field,SimpleNamespace,acquire,t,np,restricted
import csv
import matplotlib.pyplot as plt
lock=acquire()
dest=ROOT/'phase2'
rows=list(csv.DictReader(open(dest/'summary.csv')))
assert len(rows)==36
t.manual_seed(206)
with t.no_grad():
 for row in rows:
  v=row['variant'];split=row['split']
  a=SimpleNamespace(split=split,width=128,method='hash')
  D=Data(a);M=Field(a,D)
  tag=f'{split}-hash-128-3000-206-512-holdout-{v}'+('-0.01' if v=='angular' else '')
  M.models.load_state_dict(t.load(ROOT/'checkpoints'/tag/'3000.pt',weights_only=True,map_location='cpu'))
  x=D.lo+t.rand(2048,3,device='cuda')*(D.hi-D.lo)
  d=t.nn.functional.normalize(t.randn_like(x),dim=-1)
  def get(d):
   if v in ('base','angular'):return M.models[0](x,d)
   return restricted(M.models[0],x,d,v,-1 if D.real else 1)
  c,s=get(d);c2,s2=get(-d)
  if v in ('spatial','independent'):assert t.equal(s,s2)
  if v in ('constant','independent'):assert t.equal(c,c2)
  if v=='spatial': assert not t.equal(c,c2)
print('36 trained models checked')
fig,axes=plt.subplots(1,3,figsize=(14,4.4))
for ax,key,title,limit in zip(axes,['delta_psnr','delta_iou','delta_lpips'],['PSNR (dB) ↑','Silhouette IoU ↑','LPIPS ↓'],[3,.5,.1]):
 vals=np.array([float(r[key]) for r in rows]).reshape(6,6)[:,1:]
 ax.imshow(vals,cmap='RdBu_r' if key=='delta_lpips' else 'RdBu',vmin=-limit,vmax=limit,aspect='auto')
 for (i,j),val in np.ndenumerate(vals):ax.text(j,i,f'{val:+.3f}',ha='center',va='center',fontsize=9,color='white' if abs(val)>.65*limit else 'black')
 ax.set_xticks(range(5),list('BCDEF'));ax.set_yticks(range(6),['Low → high','High → low','Lego high','Mixed views','Pos3b','Lego'] if ax==axes[0] else ['']*6)
 ax.set_title(title)
fig.suptitle('Phase Two   |   Change from A at 3,000 updates   |   Blue indicates improvement')
fig.tight_layout();fig.savefig(dest/'changes.png',dpi=160)
