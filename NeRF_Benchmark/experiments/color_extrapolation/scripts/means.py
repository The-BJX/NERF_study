import csv,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'overnight'
a=list(csv.DictReader(open(root/'table.csv')))
keys=['val','psnr','fg_psnr','lpips','iou','leak']
out=[]
for split,case,steps in sorted(set((x['split'],x['case'],x['steps']) for x in a)):
 rows=[r for r in a if (r['split'],r['case'],r['steps'])==(split,case,steps)]
 values=np.array([[float(r[k]) for k in keys] for r in rows])
 print(split,case,steps,len(rows),*np.round(values.mean(0),3))
 out.append(dict(split=split,case=case,steps=steps,seeds=len(rows),**dict(zip(keys,values.mean(0))),**dict(zip([k+'_sd' for k in keys],values.std(0,ddof=1) if len(rows)>1 else ['']*len(keys)))))
with open(root/'means.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
