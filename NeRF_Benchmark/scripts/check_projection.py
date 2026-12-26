import sys, torch as t, numpy as np,json
from types import SimpleNamespace as NS
from PIL import Image,ImageDraw
from run import Data
from graph import Graph
a=NS(split="newcap",width=128,steps=3000)
d=Data(a)
d.trace=__import__("pathlib").Path("experiments/random_bg/init_check.jsonl")
g=Graph(a,d)
i=max(d.ids["train"],key=lambda j: float(d.C[j,2,3].abs()))
C=d.C[i]
K=np.array([[1693.6*128/1152,0,612*128/1152],[0,1693.6*d.h/1380,610*d.h/1380],[0,0,1]])
assert np.allclose(K,d.K.cpu().numpy())
X=np.array([[x*.02,y*.02,0,1] for y in range(-1,5) for x in range(-1,5)])
q=(X@np.linalg.inv(C.cpu().numpy().astype(float)).T)[:,:3]@K.T
uv=q[:,:2]/q[:,2:]
clip=(X*[10,10,10,1])@g.camera(C).full_proj_transform.cpu().numpy()
model=(clip[:,:2]/clip[:,3:]+1)*[64,d.h/2]
err=np.linalg.norm(uv-model,axis=1).max()
assert err<.001
im=Image.open(d.root/d.frames[i]["file"]).resize((128,d.h),Image.Resampling.LANCZOS).resize((768,6*d.h))
out=Image.new("RGB",(1536,im.height+50))
for n,p in enumerate([uv,model]):
 out.paste(im,(768*n,50))
 draw=ImageDraw.Draw(out)
 draw.text((768*n+10,10),["Newcap | K after padding, cropping and resize","Graphdeco | full projection matrix"][n],font_size=22)
 pts=(p*6+[768*n,50]).reshape(6,6,2)
 for grid in [pts,pts.transpose(1,0,2)]:
  for line in grid:draw.line([tuple(v) for v in line],fill=["cyan","orange"][n],width=2)
out.save("experiments/random_bg/checkerboard.png")
data=dict(id=d.frames[i]["id"],K=K.tolist(),height=d.h,max_px=err,reference=uv.tolist(),model=model.tolist())
print(str(data)[:230])
open("experiments/random_bg/projection.json","w").write(json.dumps(data,indent=2))
