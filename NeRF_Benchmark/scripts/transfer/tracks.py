"""Explicit single-experiment entry point. Launch from NeRF_Benchmark."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slot import acquire
from run import sync, write
import score
import torch as t
from density import Evidence
from progress_frames import INTERVAL, save_frame
from fields import Scene
from learning import (batch, dataset, identity, optim, pretrain, restore, snapshot, update)

ROOT = Path("experiments/transfer")
S = [f"S{i}" for i in range(8)]
P = [f"P{i}" for i in range(9)]
C = [f"C{i}" for i in range(5)]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=S+P+C)
    p.add_argument("split")
    p.add_argument("--sources",nargs="+",default=[])
    p.add_argument("--aliases",type=Path,help="JSON map of dataset directories to physical objects")
    p.add_argument("--transfer",choices=P[1:])
    p.add_argument("--density",choices=S[1:7])
    p.add_argument("--h1",type=Path,help="Historical H1 directory for S7")
    p.add_argument("--filter",choices=["free","hidden"],default="free")
    p.add_argument("--evaluate",action="store_true",help="Score final weights on held-out test cameras")
    p.add_argument("--only-pretrain",action="store_true")
    p.add_argument("--jitter",action="store_true",help="Also use H1 jitter in B or C1–3")
    p.add_argument("--scratch-as",choices=P[1:],help="P0 architecture-matched random control")
    for key,value in dict(seed=206,width=128,batch=512,chunk=2048,steps=3000,
                          presteps=3000,inner=5,save_every=500,points=512,
                          grid=48,march=48,refresh=100,interval=5,views=0).items():
        p.add_argument("--"+key.replace("_","-"),type=int,default=value)
    for key,value in dict(fast=.01,slow=.001,outer=.001,anchor=.001,
                          sparse=.001,free=.01,prior=.01,code=.0001,
                          residual=.001,eta=1.,warmup=.2).items():
        p.add_argument("--"+key,type=float,default=value)
    a=p.parse_args()
    for key,v in vars(a).items():
        if isinstance(v,(int,float)) and (v<0 or not math.isfinite(v)):
            p.error("Numeric arguments must be finite and nonnegative")
    if min(a.width,a.batch,a.chunk,a.steps,a.presteps,a.inner,a.save_every,a.points,
           a.grid,a.march,a.refresh,a.interval,a.fast,a.slow,a.outer)<=0 or a.grid<2 or a.warmup>=1:
        p.error("Invalid schedule, grid or optimizer settings")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+",s) for s in [a.split]+a.sources):
        p.error("Use split names, not file paths")
    if (a.case in C[1:]) != bool(a.transfer) or (a.case=="C0") != bool(a.density):
        p.error("Choose --transfer for C1–4 or --density for C0 only")
    if a.case in ("C3","C4") and a.transfer not in P[4:]:
        p.error("Unknown-region supervision requires a spatial prior P4–P8")
    if a.case=="S7" and a.views:
        p.error("S7 must preserve the original training pool")
    if a.h1 and a.case!="S7":
        p.error("--h1 applies only to S7")
    a.kind = a.transfer or (a.case if a.case in P else "P0")
    if a.scratch_as and a.case!="P0":
        p.error("--scratch-as is only for P0")
    if (a.kind!="P0") != bool(a.sources) or (a.only_pretrain and not a.sources):
        p.error("Provide distinct --sources only for transfer runs")
    if a.presteps<len(a.sources):
        p.error("Every object needs a pretraining update")
    return a


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()[:16]


def checkpoint(path,state):
    tmp=path.with_suffix(".tmp")
    t.save(state,tmp)
    tmp.replace(path)


def guard():
    if shutil.disk_usage(".").free < 8*2**30:
        raise RuntimeError("Less than 8 GiB free")


def records(D):
    return dict(archive=D.m["sha256"],ids=D.ids,
                names={r:[D.frames[i]["id"] for i in ids] for r,ids in D.ids.items()})


def reset(seed):
    random.seed(seed)
    t.manual_seed(seed)


@t.no_grad()
def validate(scene):
    D=scene.D
    return sum(float(-10*(scene.render(D.C[i])[0]-D.image(i,"val")[0]).square().mean()
                     .clamp_min(1e-12).log10()) for i in D.ids["val"])/len(D.ids["val"])


def adapt(scene, a, folder, method, initial):
    D,m=scene.D,scene.model
    if initial:
        restore(m,initial["weights"])
    slow = 0 if a.kind=="P2" else a.slow
    opt=optim(m,a.fast,slow)
    anchor={n:p.detach().clone() for n,p in m.named_parameters()
            if initial and not m.fast(n) and p.requires_grad}
    teacher=copy.deepcopy(m).requires_grad_(False) if a.case in ("C3","C4") else None
    evidence=Evidence(D,a) if method!="S0" else None
    jitter=a.jitter or a.case in S or a.case in ("C0","C4")
    resume=folder/"resume.pt"
    history=[]
    first,elapsed=0,0.
    if resume.exists():
        state=t.load(resume,map_location="cpu",weights_only=True)
        restore(m,state["weights"])
        opt.load_state_dict(state["opt"])
        first,history,elapsed=state["step"],state["history"],state["seconds"]
        random.setstate(state["rng"])
        t.cuda.set_rng_state(state["cuda"])
        if state["grid"] is not None:
            evidence.grid=state["grid"].cuda()
    milestones={0,10,50,100,300,1000,3000,6000,a.steps}
    if not history:
        history.append(dict(step=0,val=validate(scene),seconds=0.))
    start=sync()
    for k in range(first+1,a.steps+1):
        for g in opt.param_groups:
            g["lr"]=g["base"]*.1**((k-1)/a.steps)
        loss,i=batch(scene,D.ids["train"],k,jitter)
        penalty=loss.new_zeros(())
        if evidence and k>a.warmup*a.steps and k%a.interval==0:
            penalty=a.interval*evidence.penalty(m,method,k,teacher)
        if anchor:
            penalty=penalty+a.anchor*sum((p-anchor[n]).square().mean()
                                        for n,p in m.named_parameters() if n in anchor)
        update(loss+penalty,opt)
        row=dict(step=k,frame=i,loss=loss.item(),regularizer=penalty.item())
        history.append(row)
        if k%INTERVAL==0 or k==a.steps:
            elapsed+=sync()-start
            save_frame(scene,folder,k)
            start=sync()
        if k in milestones or k%a.save_every==0:
            guard()
            elapsed+=sync()-start
            row.update(seconds=elapsed,val=validate(scene))
            print(folder.name,row,flush=True)
            state=dict(step=k,weights=snapshot(m),opt=opt.state_dict(),history=history,
                       seconds=elapsed,cuda=t.cuda.get_rng_state(),rng=random.getstate(),
                       grid=evidence.grid if evidence else None)
            checkpoint(resume,state)
            write(folder/"history.json",history)
            start=sync()
    checkpoint(folder/"weights.pt",snapshot(m))
    return elapsed


def filter_h1(scene,a):
    path=a.h1 or Path("experiments/color_extrapolation/overnight")/(
        f"ce3-{a.split}-H-1-{a.seed}-{a.steps}")
    meta=json.loads((path/"config.json").read_text())
    cfg=meta["config"]
    if (meta["ids"]!=scene.D.ids or meta["archive"]!=scene.D.m["sha256"] or
        any(cfg[k]!=getattr(a,k) for k in ("split","width","steps","seed")) or
        cfg["variant"]!="H" or cfg["random_bg"]!=1):
        raise ValueError("Mismatched H1 data or configuration")
    weights=path/"weights.pt"
    saved=t.load(weights,map_location="cpu",weights_only=True)
    t.nn.ModuleList([scene.model.net]).load_state_dict(saved,strict=True)
    start=sync()
    scene.filter=Evidence(scene.D,a).make_filter(scene.model)
    return dict(checkpoint=str(weights),sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                filter_seconds=sync()-start)


def execute(a):
    guard()
    aliases=json.loads(a.aliases.read_text()) if a.aliases else {}
    objects=[identity(s,aliases) for s in [a.split]+a.sources]
    if len(set(objects))!=len(objects):
        raise ValueError("Repeated physical object across splits")
    reset(a.seed)
    D=dataset(a,a.split)
    if a.views:
        if a.views>len(D.ids["train"]):
            raise ValueError("Too many adaptation views")
        D.ids["train"]=random.Random(a.seed).sample(D.ids["train"],a.views)
    sources=[dataset(a,s) for s in a.sources]
    def paths(d):
        return {(d.root/f["file"]).resolve() for f in d.frames}
    seen=paths(D)
    for d in sources:
        if seen.intersection(paths(d)):
            raise ValueError("Source and target paths overlap")
        seen.update(paths(d))
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()
            if k not in ("evaluate","only_pretrain")}
    code={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
          for p in Path(__file__).parent.glob("*.py")}
    initial=None
    pre_id=None
    if sources:
        pre=dict(settings={k:config[k] for k in ("sources","kind","seed","width","batch",
                 "fast","slow","outer","presteps","inner","jitter","code","residual")},
                 sources=[records(d) for d in sources],objects=objects[1:],code=code)
        pre_id=digest(pre)
        base=ROOT/"shared"/pre_id
        base.mkdir(parents=True,exist_ok=True)
        write(base/"manifest.json",pre)
        for i,d in enumerate(sources):
            d.trace=base/f"source{i}.jsonl"
        initial=pretrain(a,a.kind,sources,base,checkpoint,guard)
        if a.only_pretrain:
            return
        sources.clear()
    reset(a.seed)
    scene=Scene(a,D,a.scratch_as or a.kind)
    method=a.density or (a.case if a.case in S else
                         {"C2":"S5","C3":"prior","C4":"S5"}.get(a.case,"S0"))
    meta=dict(config=config,object=objects[0],code=code,pretrain=pre_id,**records(D))
    if a.case=="S7":
        meta.update(filter_h1(scene,a))
    tag=f"tracks-{a.case}-{a.split}-"+digest({k:v for k,v in meta.items() if k!="filter_seconds"})
    folder=ROOT/tag
    folder.mkdir(parents=True,exist_ok=True)
    meta.update(id=tag,command=sys.argv,pretrain_seconds=initial["seconds"] if initial else 0.)
    D.trace=folder/"frames.jsonl"
    print(folder,flush=True)
    if (folder/"result.json").exists():
        return
    write(folder/"config.json",meta)
    if a.case!="S7":
        if (folder/"weights.pt").exists():
            restore(scene.model,t.load(folder/"weights.pt",map_location="cpu",weights_only=True))
            meta["seconds"]=json.loads((folder/"history.json").read_text())[-1]["seconds"]
        else:
            meta["seconds"]=adapt(scene,a,folder,method,initial)
    write(folder/"trained.json",meta)
    if a.evaluate:
        guard()
        score.evaluate(D,scene,meta)
        if [v["index"] for v in meta["views"]]!=D.ids["test"]:
            raise ValueError("Unexpected test frame")
        write(folder/"result.json",meta)


if __name__=="__main__":
    args=arguments()
    lock=acquire()
    try:
        execute(args)
    except Exception:
        ROOT.mkdir(parents=True,exist_ok=True)
        with (ROOT/"errors.log").open("a") as f:
            print(sys.argv,file=f)
            traceback.print_exc(file=f)
        raise
