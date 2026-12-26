from pathlib import Path
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
root=Path(__file__).resolve().parents[1]
out=root/'phase2'
out.mkdir(exist_ok=True)
variants=['base','constant','azimuth','angular','spatial','independent']
labels=['A Original','B Fixed RGB direction','C Azimuth only','D Angular loss','E Spatial density','F Both fixed']
def read(p):return json.loads(p.read_text())
def save(file,rows):
 with (out/file).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[];allrows=[];audits=[]
for split in ['newcap_v1','newcap_v2','lego_high','newcap','pos3b','lego']:
 ss=read(Path('datasets/splits')/(split+'.json'))
 refs={x['index']:x['id'] for k in ['train','test','val'] for x in ss[k]}
 original={k:{x['id'] for x in ss[k]} for k in ['train','test','val']}
 folders=[]; histories=[]
 for j,v in enumerate(variants):
  tag=split+'-hash-128-3000-206-512-holdout-'+v+('-0.01' if v=='angular' else '')
  ck=root/'checkpoints'/tag
  paths=list((root/'metrics'/tag).glob('3000-test-*-baseline'))
  if not paths or not (ck/'completed.json').exists():break
  run=paths[0];files=sorted(run.glob('*/record.json'))
  if len(files)!=len(ss['test']):break
  m=read(ck/'manifest.json');test=read(run/'manifest.json')
  assert test['ids']==m['ids'] and m['source']==test['source']
  assert test['checkpoint']==hashlib.sha256((ck/'3000.pt').read_bytes()).hexdigest()
  ids={k:{refs[i] for i in ix} for k,ix in m['ids'].items()}
  assert ids['train'].isdisjoint(ids['val']|ids['test']) and ids['val'].isdisjoint(ids['test'])
  assert ids['test']==original['test'] and ids['train']|ids['val']==original['train']|original['val']
  if j==0:pool=ids
  assert ids==pool
  for folder,keys in [(ck,{'train','val'}),(run,{'test'})]:
   logs={k:set() for k in keys}
   for line in (folder/'frame_loads.jsonl').read_text().splitlines():
    key,loaded=json.loads(line);logs[key].update(loaded)
   assert all(logs[k]==ids[k] for k in keys)
  hist=read(ck/'history.json'); histories.append(hist)
  assert hist[-1]['step']==3000
  audits.append(dict(split=split,variant=v,train=len(ids['train']),val=len(ids['val']),test=len(ids['test']),min_disk=min(h['free_GiB'] for h in hist),peak_MiB=read(ck/'completed.json')['peak_MiB']))
  data=[read(f) for f in files]
  assert {x['frame'] for x in data}==ids['test']
  arr=[dict(split=split,variant=v,id=x['frame'],**x['metrics']['baseline'],**x['geometry']) for x in data]
  allrows.extend(arr)
  row=dict(split=split,variant=v,val_psnr=hist[-1]['val_psnr'])
  for k in ('psnr','fg_psnr','ssim','lpips','fg_mae','iou','leak'):
   row[k]=np.mean([x[k] for x in arr])
  if j==0:base=row.copy();per={x['id']:x['psnr'] for x in arr}
  row['wins']=sum(x['psnr']>per[x['id']] for x in arr)
  for k in ('psnr','fg_psnr','iou','leak','lpips'):row['delta_'+k]=row[k]-base[k]
  summary.append(row);folders.append(files[0].parent)
 if len(folders)==6:
  fig,axes=plt.subplots(6,5,figsize=(10,13))
  for i,folder in enumerate(folders):
   for ax,key in zip(axes[i],['gt','baseline','gray','opacity','depth']):
    ax.imshow(Image.open(folder/(key+'.png')),cmap='gray',vmin=0,vmax=255)
    ax.set_xticks([]);ax.set_yticks([])
   axes[i,0].set_ylabel(labels[i],rotation=0,ha='right',va='center')
  for ax,key in zip(axes[0],['Reference','RGB','Gray','Opacity','Depth']):ax.set_title(key)
  fig.tight_layout();fig.savefig(out/(split+'.png'),dpi=135);plt.close(fig)
  fig,ax=plt.subplots(1,2,figsize=(10,4))
  for label,h in zip(labels,histories):
   for axis,k in zip(ax,['rgb','val_psnr']):
    axis.plot([x['step'] for x in h if k in x],[x[k] for x in h if k in x],label=label)
    axis.set(xlabel='Updates',ylabel=k)
  ax[0].set_yscale('log');ax[1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/(split+'_curves.png'));plt.close(fig)
if summary:
 save('summary.csv',summary);save('views.csv',allrows);save('audit.csv',audits)
 print(len(summary),len(allrows))
 for x in summary: print(x['split'],x['variant'],*[round(x[k],4) for k in ['psnr','fg_psnr','iou','leak','lpips','delta_psnr','wins']])
