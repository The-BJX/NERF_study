from pathlib import Path
import csv,json,numpy as np
root=Path(__file__).resolve().parents[1]/'overnight'
rows=[]
def read(s,c,z):
 return {x['id']:x for x in json.loads((root/f'ce3-{s}-{c}-1-{z}-3000/result.json').read_text())['views']}
for s in ('newcap_v1','newcap_v2','lego_high'):
 standard='lego' if s=='lego_high' else 'newcap'
 for z in [206,207,208]:
  data=[read(split,c,z) for split in (standard,s) for c in ('M','H')]
  ids=set.intersection(*(set(x) for x in data))
  assert len(ids)==(31 if s=='lego_high' else 20)
  for key in ('psnr','fg_psnr','lpips','iou'):
   m,h,m2,h2=[np.mean([x[i][key] for i in sorted(ids)]) for x in data]
   rows.append(dict(split=s,seed=z,count=len(ids),metric=key,mixed_change=h-m,restricted_change=h2-m2,interaction=h2-m2-h+m))
 print(s,np.mean([[r['mixed_change'],r['restricted_change'],r['interaction']] for r in rows if r['split']==s and r['metric']=='fg_psnr'],axis=0))
with (root/'common_views.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
