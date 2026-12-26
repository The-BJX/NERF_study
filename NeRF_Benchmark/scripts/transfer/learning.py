"""Object isolation, H1 batches, shared training and first-order episodes."""
import copy
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace
import torch as t

from run import Data, sync
import background
from fields import Scene
from progress_frames import INTERVAL, save_frame


def dataset(args, split):
    d = Data(SimpleNamespace(split=split, width=args.width))
    if not d.ids["val"]:
        pool = list(d.ids["train"])
        random.Random(206).shuffle(pool)
        cut = max(1, len(pool)//10)
        d.ids.update(train=pool[cut:], val=pool[:cut])
    seen = set()
    for role, ids in d.ids.items():
        names = {d.frames[i]["file"] for i in ids}
        if not ids or len(names) != len(ids) or seen.intersection(names):
            raise ValueError(f"Invalid {split} partition: {role}")
        seen.update(names)
    return d


def identity(split, aliases):
    dataset_name = json.loads(Path("datasets/splits", split+".json").read_text())["dataset"]
    return aliases.get(dataset_name, dataset_name)


def snapshot(model, fast=None):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()
            if fast is None or model.fast(n) == fast}


@t.no_grad()
def restore(model, state):
    # Target camera frame and spatial normalization are never loaded from a source.
    params = dict(model.named_parameters())
    for name, value in state.items():
        params[name].copy_(value)


def optim(model, fast, slow):
    groups = []
    for flag, lr in [(True, fast), (False, slow)]:
        params = [p for n, p in model.named_parameters() if model.fast(n)==flag and p.requires_grad]
        if params and lr:
            groups.append(dict(params=params, lr=lr, base=lr))
        elif not lr:
            for p in params:
                p.requires_grad_(False)
    return t.optim.Adam(groups, betas=(.9,.99), eps=1e-12)


def batch(scene, pool, k, jitter=True, query=False):
    a, D, m = scene.a, scene.D, scene.model
    i = random.choice(pool)
    gt, mask = D.image(i, "train")
    fg = t.where(mask.flatten()>.5)[0]
    if not len(fg):
        raise ValueError(f"No foreground in training frame {i}")
    count = a.batch//2
    ix = t.cat([fg[t.randint(len(fg),(count,),device="cuda")],
                t.randint(D.w*D.h,(a.batch-count,),device="cuda")])
    target = gt.reshape(-1, 3)[ix]
    alpha = mask.flatten()[ix]
    bg = target.new_ones(3) if query else target.new_tensor(background.color(a.seed,k))
    if not query:
        target = background.compose(target, alpha, bg)
    scene.offset = (random.Random(f"jitter:{a.seed}:{k}").uniform(-math.pi/12, math.pi/12)
                    if jitter and not query else 0.)
    rays = scene.rays(D.C[i], ix)
    out = scene.call(*rays, True, bg)
    loss = (out["rgb"]-target).square().mean()+.1*(out["acc"].flatten()-alpha).square().mean()
    if m.latent:
        loss = loss+a.code*(m.shape.square().mean()+m.texture.square().mean())
    if m.local and m.kind != "P5":
        loss = loss+a.residual*m.net.encoder.params.square().mean()
    return loss, i


def update(loss, opt):
    if not t.isfinite(loss):
        raise FloatingPointError("Nonfinite objective")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def episode_pools(D, kind, seed):
    ids = list(D.ids["train"])
    if len(ids)<2:
        raise ValueError("Meta-training requires multiple views")
    if kind == "P8":
        ids.sort(key=lambda i:D.frames[i]["elevation"])
        cut = len(ids)//2
        angle = D.frames[ids[cut]]["elevation"]
        low = [i for i in ids if D.frames[i]["elevation"]<angle]
        high = [i for i in ids if D.frames[i]["elevation"]>=angle]
        if not low:
            raise ValueError("No distinct lower elevations for P8")
        return low, high
    random.Random(seed).shuffle(ids)
    cut = max(1,len(ids)//4)
    return ids[cut:], ids[:cut]


def meta_step(scene, outer, k, log):
    a = scene.a
    support, query = episode_pools(scene.D, scene.model.kind, a.seed+k)
    inner = copy.copy(scene)
    inner.model = copy.deepcopy(scene.model)
    opt = optim(inner.model, a.fast, a.slow)
    used = []
    for j in range(a.inner):
        loss, i = batch(inner, support, (k-1)*a.inner+j+1, a.jitter)
        update(loss, opt)
        used.append(i)
    inner.model.zero_grad(set_to_none=True)
    loss, i = batch(inner, query, k, query=True)
    if not t.isfinite(loss):
        raise FloatingPointError("Nonfinite query loss")
    loss.backward()
    outer.zero_grad(set_to_none=True)
    for initial, adapted in zip(scene.model.parameters(),inner.model.parameters()):
        if adapted.grad is not None:
            initial.grad = adapted.grad.detach()
    outer.step()
    log.append(dict(episode=k,support=used,query=i))
    return loss


def cpu_tree(x):
    if t.is_tensor(x):
        return x.detach().cpu().clone()
    if isinstance(x,dict):
        return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list):
        return [cpu_tree(v) for v in x]
    return x


@t.no_grad()
def bind_source(scene, data):
    scene.D = data
    m = scene.model
    m.net.norm_scale.copy_(1/(data.hi-data.lo).max())
    m.net.norm_offset.copy_(data.mid-.5/m.net.norm_scale)
    m.axis.copy_(m.axis.new_tensor([1,-1,-1] if data.real else [1,1,1]))


@t.no_grad()
def source_frames(scene, sources, bank, fresh, folder, step, kind):
    # Even sampling intervals would otherwise always select the same object
    # for a two-object round robin. Restore parameters in place for Adam.
    original = scene.D
    current = snapshot(scene.model, True) if bank else None
    mode = ("shared decoder and source grid/codes" if bank else
            "sequential field" if kind == "P1" else "outer initialization before inner adaptation")
    try:
        for j, data in enumerate(sources):
            bind_source(scene, data)
            if bank:
                restore(scene.model, bank.get(j, fresh))
            save_frame(scene, folder, step, f"source_{j:02d}", mode)
    finally:
        bind_source(scene, original)
        if current is not None:
            restore(scene.model, current)


def pretrain(a, kind, sources, folder, checkpoint, guard):
    """P1 sequential. P2–6 share slow weights. P7/8 learn an initialization."""
    path = folder/"initial.pt"
    if path.exists():
        return t.load(path, map_location="cpu", weights_only=True)
    meta = kind in ("P7","P8")
    scene = Scene(a, sources[0], kind)
    m = scene.model
    outer = optim(m, a.outer if meta else a.fast, a.outer if meta else a.slow)
    fresh = snapshot(m, True)
    bank, moments, log = {}, {}, []
    first, elapsed = 0, 0.
    resume = folder/"pretrain.pt"
    if resume.exists():
        z = t.load(resume,map_location="cpu",weights_only=True)
        restore(m,z["model"])
        outer.load_state_dict(z["opt"])
        bank,moments,log = z["bank"],z["moments"],z["log"]
        first,elapsed = z["k"],z["seconds"]
        random.setstate(z["rng"])
        t.cuda.set_rng_state(z["cuda"])
    start = sync()
    for k in range(first+1,a.presteps+1):
        idx = ((k-1)*len(sources)//a.presteps if kind=="P1" else (k-1)%len(sources))
        D = sources[idx]
        bind_source(scene, D)
        if meta:
            loss = meta_step(scene,outer,k,log)
        else:
            if kind!="P1":
                restore(m,bank.get(idx,fresh))
                for n,p in m.named_parameters():
                    if m.fast(n):
                        outer.state.pop(p,None)
                        if n in moments.get(idx,{}):
                            outer.state[p]={key:(v if key=="step" else v.to(p.device))
                                            for key,v in moments[idx][n].items()}
            loss,i = batch(scene,D.ids["train"],k,a.jitter)
            update(loss,outer)
            log.append(dict(step=k,frame=i))
            if kind!="P1":
                bank[idx]=snapshot(m,True)
                moments[idx]={n:cpu_tree(outer.state[p]) for n,p in m.named_parameters()
                              if m.fast(n) and p in outer.state}
        log[-1].update(source=idx,loss=loss.item())
        D.cache.clear()
        if k%INTERVAL==0 or k==a.presteps:
            elapsed += sync()-start
            source_frames(scene, sources, bank, fresh, folder, k, kind)
            start = sync()
        if k%a.save_every==0 or k==a.presteps:
            guard()
            checkpoint(resume,dict(k=k,model=snapshot(m),opt=outer.state_dict(),bank=bank,
                       moments=moments,log=log,seconds=elapsed+sync()-start,
                       rng=random.getstate(),cuda=t.cuda.get_rng_state()))
    result=dict(weights=snapshot(m,None if meta or kind=="P1" else False),
                seconds=elapsed+sync()-start,kind=kind)
    checkpoint(path,result)
    return result
