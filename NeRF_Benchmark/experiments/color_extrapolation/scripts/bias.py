import json,csv,numpy as np
from PIL import Image
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'overnight'
rows=[]
for split in ['newcap_v1','newcap_v2']:
 meta=json.loads(Path('datasets/processed/newcap/meta.json').read_text())
 for z in (206,207,208):
  cases=[]
  for case in ['M','H']:
   tag=f'ce3-{split}-{case}-1-{z}-3000'
   a=json.loads((root/tag/'result.json').read_text())
   def rgb(p):return np.asarray(Image.open(p),dtype=float)/255
   bias=[];res=[]
   for v in a['views']:
    d=Path('results/images',tag,str(v['index']))
    fg=np.array(Image.open(Path('datasets/processed/newcap',meta['frames'][v['index']]['mask'])).resize((128,153),Image.Resampling.LANCZOS))>127
    e=(rgb(d/'rgb.png')-rgb(d/'gt.png'))[fg]
    bias.append((e.mean(0)**2).mean());res.append(e.var(0).mean())
   cases.append(np.mean([bias,res],axis=1))
  b,r=cases[0]-cases[1]
  print(split,z,b,r,b/(b+r))
  rows.append(dict(split=split,seed=z,bias_mse_reduction=b,centered_mse_reduction=r,bias_fraction=b/(b+r)))
with (root/'bias.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
