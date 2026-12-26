from pathlib import Path
import csv,json,numpy as np
root=Path(__file__).resolve().parents[1]/'overnight'
rows=[]
for h in sorted(root.glob('ce3-*-H-1-*/result.json')):
 a=json.loads(h.read_text());b=json.loads(Path(str(h).replace('-H-1-','-M-1-')).read_text())
 assert a['ids']==b['ids'] and a['archive']==b['archive']
 for x,y in zip(a['views'],b['views'],strict=True):
  assert x['id']==y['id']
  rows.append(dict(split=a['config']['split'],seed=a['config']['seed'],steps=a['config']['steps'],frame=x['id'],**{k:x[k]-y[k] for k in ['psnr','fg_psnr','ssim','lpips','iou','leak']}))
with (root/'paired_views.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for s in ('newcap_v1','newcap_v2','lego_high'):
 a=[x for x in rows if x['split']==s and x['steps']==3000]
 print(s,len(a),sum(x['fg_psnr']>0 for x in a),sum(x['psnr']>0 for x in a),np.percentile([x['fg_psnr'] for x in a],[5,50,95]))
