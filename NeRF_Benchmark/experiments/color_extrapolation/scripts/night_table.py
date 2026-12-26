import json,csv,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
f=root/'overnight'
rows=[]
keys='psnr fg_psnr ssim lpips iou leak'.split()
for p in sorted(f.glob('*/result.json')):
 r=json.loads(p.read_text());a=r['config'];ids=r['ids']
 split=json.loads(Path('datasets/splits',a['split']+'.json').read_text())
 idmap={e['index']:e['id'] for k in ['train','val','test'] for e in split[k]}
 assert ids['test']==[e['index'] for e in split['test']]
 assert len(set(sum(ids.values(),[])))==sum(map(len,ids.values()))
 events={k:set() for k in ids}
 for line in (p.parent/'frames.jsonl').read_text().splitlines():
  role,names=json.loads(line);events[role].update(names)
 assert all(events[k]=={idmap[j] for j in ids[k]} for k in ids)
 assert all(np.isfinite(r['metrics'][k]) for k in keys)
 rows.append(dict(split=a['split'],case=a['variant']+str(a['random_bg']),seed=a['seed'],steps=a['steps'],val=r['history'][-1]['val_psnr'],**{k:r['metrics'][k] for k in keys}))
with (f/'table.csv').open('w',newline='') as out:
 w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for row in rows: print(*list(row.values())[:4],*[round(row[k],3) for k in ['val','psnr','fg_psnr','lpips','iou','leak']])
