"""Score linear-renderer outputs after sRGB conversion. No optimization."""
import argparse, csv, json, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity

os.chdir(Path(__file__).resolve().parent)
p=argparse.ArgumentParser()
p.add_argument("--live",action="store_true")
p.add_argument("--lpips",action="store_true")
p.add_argument("--seed",type=int,choices=[206,207,208],default=206)
args=p.parse_args()
if args.seed!=206 and not args.live: p.error("Additional seeds require --live")
out=Path("out")
out.mkdir(exist_ok=True)
tag=str(args.seed) if args.live else "replay"
ref=json.load(open("result.json" if args.seed==206 else f"other/{tag}.json"))
ids=ref["ids"]["test"]
data=np.load("inputs.npz")
gt=data["gt"].astype(np.float32)/255
mask=data["mask"]>127
r=np.load(out/f"live{tag}.npz" if args.live else "replay.npz")
rgb,a,z,keep=[r[k] for k in ("rgb","alpha","depth","keep")]
assert gt.shape==rgb.shape==(140,153,128,3) and mask.shape==keep.shape==z.shape==a.shape
assert np.isfinite(rgb).all() and np.isfinite(a).all()
if args.lpips:
    import torch,lpips
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=lpips.LPIPS(net="vgg").to(device).eval()
    def batch(v):
        return torch.from_numpy(v).permute(0,3,1,2).to(device)*2-1
def db(e):
    return float(-10*np.log10(max(float(e.mean()),1e-12)))
rows=[]
summary=[]
for h in [0,1]:
    y=np.where(keep[...,None],rgb,1.) if h else rgb
    opacity=a*keep if h else a
    vals=[]
    if args.lpips:
        with torch.inference_mode():
            for k in range(0,len(gt),8):
                vals.extend(net(batch(gt[k:k+8]),batch(y[k:k+8])).flatten().tolist())
    group=[]
    for i,index in enumerate(ids):
        e=((gt[i]-y[i])**2).mean(-1)
        fg=mask[i]
        pred=opacity[i]>.5
        row=dict(index=index,hull=h,psnr=db(e),fg=db(e[fg]),ssim=float(structural_similarity(gt[i],y[i],channel_axis=2,data_range=1,gaussian_weights=True,use_sample_covariance=False)),iou=float((pred&fg).sum()/(pred|fg).sum()),leak=float(opacity[i][~fg].mean()))
        if vals: row["lpips"]=vals[i]
        group.append(row)
    rows.extend(group)
    mean={k:float(np.mean([x[k] for x in group])) for k in group[0] if k not in ("index","hull")}
    summary.append(dict(hull=h,**mean))
    print(summary[-1])
with open(out/f"{tag}.csv","w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(out/f"{tag}.json").write_text(json.dumps(summary,indent=2))
# Pick different diagnostic examples after scoring, never used for fitting.
worst=min(range(140),key=lambda i:rows[i+140]["fg"])
edge=min((i for i in range(140) if i!=worst),key=lambda i:rows[i+140]["iou"])
canvas=Image.new("RGB",(5*256,2*360),"#101820")
draw=ImageDraw.Draw(canvas)
for n,i in enumerate([worst,edge]):
    valid=keep[i] & (a[i]>.5)
    near,far=np.percentile(z[i][valid],[2,98])
    d=np.where(valid,.12+.88*np.clip((z[i]-near)/max(far-near,1e-6),0,1),0)
    err=np.abs(gt[i]-y[i])*3
    for j,(label,v) in enumerate(zip(["Reference","Raw","Hull","Depth","3x absolute error"],[gt[i],rgb[i],y[i],d,err])):
        x,t=j*256,n*360
        draw.text((x+6,t+4),label,fill="white",font_size=18)
        canvas.paste(Image.fromarray((v.clip(0,1)*255).round().astype("uint8")).resize((256,306)),(x,t+30))
    draw.text((6,t+337),"View %d    FG %.3f dB    IoU %.4f"%(ids[i],rows[140+i]["fg"],rows[140+i]["iou"]),fill="white",font_size=16)
canvas.save(out/f"{tag}.png")
for h in (0,1):
    for key in ("psnr","fg","ssim","iou","leak"):
        delta=abs(summary[h][key]-ref["rows"][h][key])
        if delta>(.03 if key in ("psnr","fg") else .003):
            raise ValueError(f"Check renderer, seed and inputs: {key} drift {delta}")

