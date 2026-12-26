"""Run from NeRF_Benchmark with the core Python environment."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]/'scripts'))
import numpy as np
import torch as t
from run import Data, Field, tensor, write, render_rays, sync
from score import png, structural_similarity, lpips
from slot import acquire
from probe import isolate, elevation, rotate, color, angular_penalty


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def views(data, mode, centers, angles, up, count):
    target = tensor(data.m['target'])
    if mode != 'orbit':
        if not data.ids[mode]:
            raise ValueError("No validation partition. Use fresh train-only holdout fits.")
        for i in data.ids[mode]:
            direction = data.C[i,:3,3]-target
            yield str(i), data.C[i], i, elevation(direction,up).rad2deg().item()
        return
    radius = (centers-target).norm(dim=-1).median().item()
    for j,deg in enumerate([-angles.median().rad2deg().item(),20,30,45,60,75]):
        b = math.radians(deg)
        for k in range(count):
            a = 2*math.pi*k/count
            r = np.array([math.cos(a)*math.cos(b), math.sin(a)*math.cos(b),up*math.sin(b)])
            right = np.cross(-r,[0,0,up])
            right /= np.linalg.norm(right)
            C = np.eye(4)
            C[:3,:3] = np.stack((right,np.cross(-r,right),-r),1)
            C[:3,3] = target.cpu().numpy()+radius*r
            yield f'orbit_{j}_{k:02}',tensor(C),None,deg


def holdout(data):
    if data.ids['val']:
        return
    ids = list(data.ids['train'])
    random.Random(206).shuffle(ids)
    cut = max(1,len(ids)//10)
    data.ids.update(val=ids[:cut],train=ids[cut:])


def restricted(net, x, d, variant, up):
    fixed = d.new_tensor([1.,0.,0.]).expand_as(d)
    if variant == 'independent':
        return net(x, fixed)
    if variant == 'spatial':
        _, sigma = net(x, fixed)
        return color(net, net.features(x), d), sigma
    if variant not in ('constant', 'azimuth'):
        raise ValueError(variant)
    modified = fixed if variant == 'constant' else rotate(d,0.,up)
    _,sigma = net(x,d)
    return color(net,net.features(x),modified),sigma


def training_call(net, variant, up, sign, rays, fit):
    last = []
    def query(x,d):
        if variant == 'base':
            return net(x,d)
        if variant == 'angular':
            rgb,sigma = net(x,d)
            if fit:
                last[:] = [(x,d,rgb)]
            return rgb,sigma
        return restricted(net,x,d,variant,up)
    out = render_rays(query,*rays,32,16,fit)
    reg = angular_penalty(net,*last[0],out['weights'],up,sign) if last else 0.
    return out,reg


def train(field,data,args,folder,up):
    net = field.models[0]
    rng = random.Random(206)
    state = folder/'resume.pt'
    start,history = 0,[]
    if state.exists():
        saved = t.load(state,map_location='cpu',weights_only=False)
        field.restore(saved['state'])
        rng.setstate(saved['rng'])
        t.cuda.set_rng_state(saved['cuda'])
        t.set_rng_state(saved['cpu'])
        start,history = saved['step'],saved['history']
    sign = -1 if args.split=='newcap_v2' else 1
    for k in range(start+1,args.steps+1):
        for g,rate in zip(field.opt.param_groups,field.rates):
            g['lr'] = rate*0.1**((k-1)/args.steps)
        i = rng.choice(data.ids['train'])
        gt,mask = data.image(i,'train')
        fg = t.where(mask.flatten()>.5)[0]
        ix = t.cat((fg[t.randint(len(fg),(256,),device='cuda')],
                    t.randint(data.w*data.h,(256,),device='cuda')))
        out,reg = training_call(net,args.variant,up,sign,field.rays(data.C[i],ix),True)
        mse = (out['rgb']-gt.reshape(-1,3)[ix]).square().mean()
        loss = mse+args.lam*reg
        if not t.isfinite(loss):
            raise FloatingPointError(k)
        field.opt.zero_grad(set_to_none=True)
        loss.backward()
        field.opt.step()
        if k%50==0 or k==args.steps:
            import shutil
            free=shutil.disk_usage('.').free/2**30
            if free<5:
                raise RuntimeError("Free space below 5 GiB")
            history.append(dict(step=k,loss=float(loss),rgb=float(mse),angular=float(reg),free_GiB=free))
        if k in (100,300,1000,3000,6000,args.steps) or k%3000==0:
            with t.no_grad():
                scores=[]
                for j in data.ids['val']:
                    pred = t.cat([training_call(net,args.variant,up,sign,r,False)[0]['rgb']
                                  for r in chunks(field,data.C[j],args.chunk)])
                    truth = data.image(j,'val')[0].reshape(-1,3)
                    scores.append(float(-10*(pred-truth).square().mean().clamp_min(1e-12).log10()))
                history[-1]['val_psnr']=float(np.mean(scores))
            write(folder/'history.json',history)
            t.save(field.models.state_dict(),folder/f'{k}.pt')
            t.save(dict(step=k,history=history,state=field.state(),rng=rng.getstate(),
                        cpu=t.get_rng_state(),cuda=t.cuda.get_rng_state()),folder/'next.tmp')
            (folder/'next.tmp').replace(state)


def chunks(field,C,size):
    return zip(*(x.split(size) for x in field.rays(C)))


def sensitivity(net,maps,up,angle,folder):
    idx = ((maps['opacity']>.9)&(maps['peak']>.05)).flatten().nonzero().flatten()
    if not len(idx):
        return
    idx = idx[::max(1,len(idx)//512)][:512]
    points = maps['surface'].reshape(-1,3)[idx]
    feat = net.features(points)
    dirs = t.nn.functional.normalize(points-maps['camera'],dim=-1)
    def query(deg):
        return color(net,feat,rotate(dirs,-math.radians(deg),up))
    deg = np.arange(0,81,2)
    rgb = np.stack([query(a).cpu().numpy() for a in deg])
    # Counterfactual density diagnostic only. Never feed these values into rendering.
    sigma = np.stack([net(points, rotate(dirs,-math.radians(a),up))[1].flatten().cpu().numpy()
                      for a in deg])
    ref = query(angle).cpu().numpy()
    speed = np.linalg.norm(np.gradient(rgb,np.deg2rad(deg),axis=0),axis=-1)
    np.savez_compressed(folder/'sensitivity.npz',degrees=deg,points=points.cpu().numpy(),
        pixels=idx.cpu().numpy(),rgb=rgb,variance=rgb.var(0),derivative=speed,
        sigma_probe=sigma,change=np.linalg.norm(rgb-ref,axis=-1))


@t.no_grad()
def evaluate(field,data,args,folder,up):
    centers = data.C[data.ids['train'],:3,3]
    angles = elevation(tensor(data.m['target'])-centers,up)
    net=field.models[0].eval()
    metric = None if args.mode=='orbit' else lpips.LPIPS(net='vgg',verbose=False).cuda().eval()
    for name,C,i,deg in views(data,args.mode,centers,angles,up,args.azimuths):
        dest = folder/name
        dest.mkdir(exist_ok=True)
        if (dest/'record.json').exists():
            continue
        errors,times,buffers = {},{},{}
        if i is not None:
            gt,mask=data.image(i,args.mode)
            fg=mask>.5
            if not fg.any() or fg.all():
                raise ValueError('Invalid foreground mask')
            png(dest/'gt.png',gt.cpu().numpy())
        t.cuda.reset_peak_memory_stats()
        if not getattr(args,'warmed',False):
            sample=next(chunks(field,C,args.chunk))
            for _ in range(3):
                field.call(*sample,False)
            args.warmed=True
        start=sync()
        for rays in chunks(field,C,args.chunk):
            if args.variant=='base' and not args.baseline_only:
                images,maps=isolate(field,rays,centers,angles,up,args.ks,args.taus,errors,times)
            else:
                from common.volume import sample_pdf,sample_stratified
                from probe import moments
                out,_=training_call(net,args.variant,up,1,rays,False)
                tc=sample_stratified(*rays[2:],32,False)
                extra=sample_pdf((tc[:,1:]+tc[:,:-1])/2,out['weights_coarse'][:,:-1],16,det=True)
                maps=moments(out['weights'],t.cat((tc,extra),1).sort(1).values)
                images={'baseline':out['rgb'],'gray':1-.5*out['acc'].expand(-1,3)}
            for key,x in (images|maps).items():
                buffers.setdefault(key,[]).append(x)
        elapsed=sync()-start
        def full(key):
            return t.cat(buffers[key]).reshape(data.h,data.w,-1).squeeze(-1)
        maps={k:full(k) for k in maps}
        acc=maps['opacity']
        valid=acc>.05
        for key in ('normalized','variance'):
            maps[key]=maps[key].masked_fill(~valid,float('nan'))
        maps['camera']=C[:3,3]
        np.savez_compressed(dest/'geometry.npz',**{k:v.cpu().numpy() for k,v in maps.items()})
        png(dest/'opacity.png',acc.cpu().numpy())
        z=(maps['normalized']-data.m['near'])/(data.m['far']-data.m['near'])
        png(dest/'depth.png',z.nan_to_num().cpu().numpy())
        if 'surface' in maps:
            sensitivity(net,maps,up,-angles.median().rad2deg().item(),dest)
        base=full('baseline')
        rows={}
        for key in images:
            img=full(key).clamp(0,1)
            a=img.cpu().numpy()
            png(dest/(key+'.png'),a)
            if key=='gray':
                continue
            diff=(img-base).abs()
            png(dest/(key+'_change.png'),(diff.mean(-1)*4).cpu().numpy())
            row=dict(change=float(diff.mean()))
            if i is not None:
                e=(img-gt).abs()
                def psnr(x):
                    return float(-10*x.square().mean().clamp_min(1e-12).log10())
                def percept(x):
                    return 2*x.permute(2,0,1)[None]-1
                row.update(psnr=psnr(e),fg_psnr=psnr(e[fg]),fg_mae=float(e[fg].mean()),
                    ssim=float(structural_similarity(a,gt.cpu().numpy(),channel_axis=2,data_range=1,
                        gaussian_weights=True,use_sample_covariance=False)),
                    lpips=float(metric(percept(img),percept(gt))))
            rows[key]=row
        geometry=dict(area=float((acc>.5).float().mean()),
                      variance=float(maps['variance'][valid].mean()) if valid.any() else None)
        if i is not None:
            geometry.update(leak=float(acc[~fg].mean()),iou=float(((acc>.5)&fg).sum()/((acc>.5)|fg).sum()))
        write(dest/'record.json',dict(frame=data.frames[i]['id'] if i is not None else name,
             elevation=deg,nearest_elevation_gap=float((angles.rad2deg()+deg).abs().min()),
             camera=C.tolist(),seconds=elapsed,components_s=times,errors=errors,geometry=geometry,
             peak_MiB=t.cuda.max_memory_allocated()/2**20,metrics=rows))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['train','val','test','orbit'])
    p.add_argument('split',choices=['newcap','newcap_v1','newcap_v2','pos3b','lego_high','lego','materials'])
    p.add_argument('--variant',choices=['base','constant','azimuth','angular','spatial','independent'],default='base')
    p.add_argument('--fresh',action='store_true',help='Use the separate training ablation family')
    p.add_argument('--baseline-only',action='store_true',help='Score phase-two models without color interventions')
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--at',type=int)
    p.add_argument('--lam',type=float,choices=[.001,.01,.1],default=.01)
    p.add_argument('--chunk',type=int,default=512)
    p.add_argument('--azimuths',type=int,choices=[4,12],default=4)
    p.add_argument('--ks',type=int,nargs='+',default=[4,8,16])
    p.add_argument('--taus',type=int,nargs='+',default=[10,20,30,45])
    a=p.parse_args()
    if a.mode=='train':
        a.fresh=True
        if a.at is not None or a.baseline_only:
            p.error('--at and --baseline-only are evaluation options')
    if a.variant!='base':
        a.baseline_only = a.mode!='train'
    if not a.fresh and a.variant!='base':
        p.error('Use --fresh for trained ablations')
    if a.steps<100 or a.chunk<1 or not set(a.ks)<={4,8,16} or not set(a.taus)<={10,20,30,45}:
        p.error('Check steps, chunk or prespecified grid')
    lock=acquire()
    t.manual_seed(206)
    random.seed(206)
    np.random.seed(206)
    cfg=SimpleNamespace(method='hash',width=128,steps=a.steps,split=a.split,batch=512,chunk=a.chunk)
    data=Data(cfg)
    if a.fresh:
        holdout(data)
    train_ids=set(data.ids['train'])
    if not train_ids or train_ids.intersection(data.ids['test']+data.ids['val']) or len(train_ids)<max(a.ks):
        raise ValueError('Invalid training pool')
    up=-1 if data.real else 1
    field=Field(cfg,data)
    tag=f'{a.split}-hash-128-{a.steps}-206-512'
    if a.fresh:
        tag+=f'-holdout-{a.variant}'+(f'-{a.lam}' if a.variant=='angular' else '')
    ck=ROOT/'checkpoints'/tag if a.fresh else Path('checkpoints')/tag
    at=a.at or a.steps
    if not 1 <= at <= a.steps:
        p.error('Checkpoint step must be within the original schedule')
    file=ck/f'{at}.pt'
    if not a.fresh:
        prior=json.loads((Path('results/metrics')/(tag+'.json')).read_text())
        if (prior['status']!='done' or prior['archive_sha256']!=data.m['sha256']
            or prior['config'].get('budget') or prior['config'].get('random_bg')
            or prior['config'].get('row_bias') or prior['id']!=tag
            or prior['config']['split']!=a.split or prior['config']['method']!='hash'):
            raise ValueError('Expected a matching white BJX hash baseline')
    elif a.mode!='train':
        prior=json.loads((ck/'manifest.json').read_text())
        if prior['ids']!=data.ids or prior['archive']!=data.m['sha256']:
            raise ValueError('Training partition or data changed')
    if a.mode=='train':
        folder=ck
    else:
        if not file.is_file():
            raise FileNotFoundError(file)
        field.models.load_state_dict(t.load(file,map_location='cpu',weights_only=True))
        folder=ROOT/'metrics'/tag/f'{at}-{a.mode}-{a.azimuths}-k{"_".join(map(str,a.ks))}-t{"_".join(map(str,a.taus))}'
        if a.baseline_only:
            folder=folder.with_name(folder.name+'-baseline')
    folder.mkdir(parents=True,exist_ok=True)
    data.trace=folder/'frame_loads.jsonl'
    source={f.name:digest(f) for f in [Path(__file__),ROOT/'scripts/probe.py',Path('scripts/run.py'),
            Path('repos/BJX/nerf_lab/common/volume.py'),Path('repos/BJX/nerf_lab/instant_ngp/model.py')]}
    meta=dict(args=vars(a),seed=206,source=source,ids=data.ids,archive=data.m['sha256'],
              hardware=t.cuda.get_device_name(),torch_version=str(t.__version__),
              train_camera_elevations=[data.frames[i]['elevation'] for i in data.ids['train']],
              checkpoint=digest(file) if a.mode!='train' else None,command=sys.argv)
    manifest=folder/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=meta:
        raise ValueError('Existing output has different provenance. Use a separate output folder.')
    write(manifest,meta)
    try:
        if a.mode=='train':
            train(field,data,a,folder,up)
            write(folder/'completed.json',dict(weights_sha256=digest(file),
                  peak_MiB=t.cuda.max_memory_allocated()/2**20))
        else:
            evaluate(field,data,a,folder,up)
    except Exception as exc:
        with (folder/'failures.log').open('a') as log:
            log.write(f'{time.ctime()} {exc!r}\n')
        raise


if __name__=='__main__':
    main()
