"""Render all held-out cameras from the frozen snapshot, with train-only carving."""
import os, sys, json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from common_eval import hull

os.chdir(Path(__file__).resolve().parent)
if sys.platform == "win32":
    dll = os.add_dll_directory(str(Path(torch.__file__).parent/"lib"))
import pyngp

def load(name):
    return json.loads(Path(name).read_text())

ref = load("result.json")
ids = ref["ids"]
split = load("newcap_v1.json")
import random
pool=[v["index"] for v in split["train"]]
random.Random(206).shuffle(pool)
assert ids == dict(train=pool[14:],val=pool[:14],test=[v["index"] for v in split["test"]])
assert len(set().union(*ids.values())) == sum(map(len,ids.values())) == 280
cfg = load("transforms.json")
assert [int(Path(f["file_path"]).stem) for f in cfg["frames"]] == ids["train"]
w,h = cfg["w"],cfg["h"]
m = load("meta.json")
def tensor(x):
    return torch.as_tensor(x,device="cuda",dtype=torch.float32)
K=tensor([[cfg["fl_x"],0,cfg["cx"]],[0,cfg["fl_y"],cfg["cy"]],[0,0,1]])
C=tensor([f["c2w"] for f in m["frames"]])
lo,hi=tensor(m["bounds_min"]),tensor(m["bounds_max"])
mid=(lo+hi)/2
train=tensor(np.load("inputs.npz")["train"])/255
def image(i,role):
    assert role=="train"
    return None,train[ids["train"].index(i)]
d=SimpleNamespace(w=w,h=h,lo=lo,hi=hi,mid=mid,rad=float((hi-mid).norm()),C=C,K=K,m=m,ids=ids,image=image)
torch.cuda.synchronize()
start=time.perf_counter()
keep=torch.stack(list(hull(d,ids["test"]).values())).cpu().numpy()
carve=time.perf_counter()-start
b=pyngp.Testbed(pyngp.TestbedMode.Nerf)
seed=int(sys.argv[1]) if len(sys.argv)>1 else 206
assert seed in (206,207,208)
# Both focal lengths use the horizontal FOV axis, matching scripts/nv.py.
b.load_snapshot(str(Path("6000.ingp" if seed==206 else f"other/{seed}.ingp").resolve()))
b.jit_fusion=False
b.snap_to_pixel_centers=True
b.fov_axis=0
b.relative_focal_length=[cfg["fl_x"]/w,cfg["fl_y"]/w]
b.screen_center=[1-cfg["cx"]/w,1-cfg["cy"]/h]
b.nerf.render_min_transmittance=1e-4
b.background_color=[0.,0.,0.,0.]
poses=(C[ids["test"]].cpu().numpy() @ np.diag([1.,-1.,-1.,1.]))[:,:3].astype('float32')
def render(pose):
    b.set_nerf_camera_matrix(pose)
    if hasattr(b,"render_with_depth"):
        return b.render_with_depth(w,h,1,True)
    b.render_mode=pyngp.RenderMode.Shade
    rgba=b.render(w,h,1,True)
    b.render_mode=pyngp.RenderMode.Depth
    return rgba,b.render(w,h,1,True)[:,:,0]
render(poses[0])
torch.cuda.synchronize()
start=time.perf_counter()
rgba,z=map(np.stack,zip(*(render(p) for p in poses)))
torch.cuda.synchronize()
dt=time.perf_counter()-start
a=rgba[...,3].clip(0,1)
x=(rgba[...,:3]+1-a[...,None]).clip(0,1)
rgb=np.where(x<=0.0031308,12.92*x,1.055*x**(1/2.4)-0.055)
Path("out").mkdir(exist_ok=True)
np.savez_compressed(f"out/live{seed}.npz",rgb=rgb,alpha=a,depth=z.reshape(a.shape)/cfg["scale"],keep=keep)
cost=dict(device=torch.cuda.get_device_name(),views=len(poses),fps=len(poses)/dt,render_seconds=dt,hull_seconds=carve)
Path(f"out/timing{seed}.json").write_text(json.dumps(cost,indent=2))
print(cost)


