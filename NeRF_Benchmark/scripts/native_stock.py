"""Confirm the original unmodified binary in the non-fused training mode."""
from show_train import b,args,t,background,Path,marks,json
import nv,pyngp,math
root=Path("experiments/native_port")
assert Path(pyngp.__file__).resolve().parent==Path("environments/ngp").resolve()
def run(name):
    p=root/(name+"-stock")
    if (p/"result.json").exists():return
    p.mkdir(exist_ok=True,parents=True)
    a=args(name,206);a.random_bg=True
    b.reset(206)
    D=b.dataset(a,name);D.trace=p/"loads.jsonl"
    M=nv.Native(a,D,p);B=M.b
    B.jit_fusion=False
    v=D.ids["val"][0];gt,mask=D.image(v,"val")
    r=dict(id="port_"+p.name,name=name,tag="stock",camera=v,ids=D.ids,history=[],steps=6000,batch=65536,seed=1337,background_seed=206,binary=str(pyngp.__file__))
    b.score.png(p/"ref.png",gt.cpu().numpy())
    elapsed=0;start=b.sync()
    for k in range(1,6001):
        B.background_color=[*background.color(206,k),1.]
        B.train(65536)
        assert B.training_step==k
        if k not in marks:continue
        elapsed+=b.sync()-start
        rgb,op,z=M.render(D.C[v])
        for key,x in [('rgb',rgb),('error',3*abs(rgb-gt)),('alpha',op),('depth',t.where(op>.1,(z-D.m['near'])/(D.m['far']-D.m['near']),0.))]:
            b.score.png(p/f'{k}_{key}.png',x.cpu().numpy())
        r['history'].append(dict(step=k,seconds=elapsed,loss=B.loss,psnr=float(-10*(rgb-gt).square().mean().log10()),iou=float(((op>.5)&(mask>.5)).sum()/((op>.5)|(mask>.5)).sum()),bg=float(op[mask==0].mean())))
        if k in (3000,6000):B.save_snapshot(str((p/f'{k}.ingp').resolve()),False)
        start=b.sync()
    r['seconds']=elapsed
    b.score.evaluate(D,M,r)
    b.write(p/'result.json',r)
if __name__=='__main__':
    lock=b.acquire()
    for name in ['newcap_v1','lego']:run(name)
