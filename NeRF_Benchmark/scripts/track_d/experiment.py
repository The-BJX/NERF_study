"""Track D. Run only from NeRF_Benchmark. No source pretraining."""
import argparse, hashlib, json, math, random, shutil, sys
from pathlib import Path
import torch as t
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'transfer'),str(HERE.parent)]
from slot import acquire
from run import write, sync, render_rays
from fields import Scene
from progress_frames import INTERVAL, save_frame
from learning import batch, dataset, restore, snapshot, update
from tracks import checkpoint, guard, validate, reset, records
from adapters import Adapter, CASES
from support import Support, rotate
import score

BASE=Path('experiments/transfer/shared/d3e84a76e879c1b3')
SHA='41b3f208a9432170c80256919697077f5c61337bc337971bdd7509501bcce40a'
ROOT=Path('experiments/track_d')


def initial():
    p=BASE/'initial.pt'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Unexpected P2 checkpoint bytes')
    z=t.load(p,map_location='cpu',weights_only=True)
    if z['kind']!='P2':
        raise ValueError('Expected P2')
    return z['weights']


def verify(m,init):
    actual=snapshot(m,False)
    if actual.keys()!=init.keys() or any(not t.equal(actual[k],v) for k,v in init.items()):
        raise ValueError('P2 decoder changed')


class Trial(Scene):
    def __init__(self,a,D,init):
        super().__init__(a,D,'P2')
        self.c=a.case
        self.adaptive=self.c in ('P3-M','P3-U')
        self.bypass=False
        self.support=Support(D) if self.c.startswith('R6') else None
        self.step=0
        restore(self.model,init)
        verify(self.model,init)
        if self.c=='R3-frozen-grid':
            # Historical P2 target grid is a diagnostic, never a fresh adaptation result.
            tag=Path('experiments/transfer')/a.fixed
            rec=json.loads((tag/'config.json').read_text())
            cfg=rec['config']
            if (rec['pretrain']!=BASE.name or cfg['case']!='P2' or rec['ids']!=D.ids
                or rec['archive']!=D.m['sha256'] or cfg['split']!=a.split
                or cfg['seed']!=a.seed or cfg['width']!=a.width):
                raise ValueError('Incompatible fixed-grid reference')
            restore(self.model,t.load(tag/'weights.pt',map_location='cpu',weights_only=True))
            verify(self.model,init)
        with t.random.fork_rng():
            t.manual_seed(a.seed+17031)
            self.adapter=Adapter(self.c,self.model.net,a.width_d).cuda()
        self.anchor={k:v.cuda() for k,v in init.items()}
        groups=[]
        for n,p in self.model.named_parameters():
            fast=self.model.fast(n)
            p.requires_grad_(self.c!='R3-frozen-grid' if fast else self.adaptive)
            if p.requires_grad:
                groups.append(dict(params=[p],base=.01 if fast else .001))
        for n,p in self.adapter.named_parameters():
            rate=a.gate_lr if n.startswith('gate.') else a.geo_lr if n.startswith('geo.') else a.lr
            groups.append(dict(params=[p],base=rate))
        self.opt=t.optim.Adam(groups,betas=(.9,.99),eps=1e-12)
        self.jitter=self.c in ('P2-J','R7','R7-R','R7-width')

    def predict(self,x,v,fit):
        m=self.model
        if self.bypass:
            return m(x,v)
        h=m.features(x)
        d=v*m.axis
        alt=rotate(v,self.offset)*m.axis if fit and self.jitter else None
        if alt is not None and self.c!='R7-R':
            d=alt
        gate=t.ones_like(d[:,:1])
        if self.c=='R6-gated' and self.support.volume is not None:
            gate=.25+.75*self.support(x,d)
        g,l,gr,lr,gate=self.adapter.correct(m,h,d,alt,self.a.strength,gate)
        if fit:
            self.last=(x,h,d,g,l,gr,lr,gate)
        return lr.sigmoid(),F.softplus(gr)*m.net.norm_scale

    def call(self,o,d,n,f,fit,bg=(1.,1.,1.)):
        out=render_rays(lambda x,v:self.predict(x,v,fit),o,d,n,f,32,16,fit,bg=bg)
        if fit:
            self.w=out['weights'].detach()
        return out

    def penalty(self):
        a,m=self.a,self.model
        x,h,d,g,l,gr,lr,gate=self.last
        w=self.w
        mass=w.sum(1,keepdim=True)
        mix=.75*t.where(mass>1e-7,w/mass.clamp_min(1e-7),1./w.shape[1])+.25/w.shape[1]
        def avg(y):
            return (mix*y.square().mean(-1).reshape_as(w)).sum(1).mean()
        self.stats=dict(gate=gate.detach().mean().item(),
                        rgb_drift=avg(lr.detach().sigmoid()-l.detach().sigmoid()).item(),
                        rho=float((lr-l).detach().norm(dim=1).mean()/l.detach().norm(dim=1).mean().clamp_min(1e-8)))
        if self.c=='P3-M':
            return .001*sum((p-self.anchor[n]).square().mean() for n,p in m.named_parameters() if n in self.anchor)
        if self.c.startswith('P') or self.c.startswith('R0'):
            return 0.
        loss=a.gate_penalty*avg(gate-1)
        if a.rc or a.rg:
            alt=rotate(d,self.offset*float(m.axis[-1])) if self.c=='R7-R' else None
            g,l,gr,lr,_=self.adapter.correct(m,h.detach(),d,alt,a.strength,gate.detach())
            ell=2*self.D.rad/128*m.net.norm_scale
            loss=loss+a.rc*avg(lr-l)+a.rg*avg((ell*F.softplus(gr)).log1p()-(ell*F.softplus(g)).log1p())
        if self.c in ('R6','R7-angular') and (self.support is None or self.support.volume is not None):
            delta=math.radians(random.Random(a.seed+self.step).choice([-30,-15,15,30]))
            d2=rotate(d,delta)
            def residual(v):
                _,base,_,new,_=self.adapter.correct(m,h.detach(),v,None,a.strength)
                return new-base
            if self.c=='R6':
                loss=loss+a.coverage*avg((1-self.support(x,d2)).sqrt()*residual(d2))
            else:
                loss=loss+a.angular*avg((residual(d2)-residual(d))/abs(delta))
        return loss


def args():
    p=argparse.ArgumentParser()
    p.add_argument('case',choices=CASES)
    p.add_argument('split',choices=['newcap_v1','newcap_v2','lego_high'])
    p.add_argument('--steps',type=int,choices=[300,3000,12000],default=300)
    p.add_argument('--seed',type=int,default=206)
    p.add_argument('--width-d',type=int,choices=[4,8,16,32],default=16)
    p.add_argument('--fixed',help='Historical P2 run ID for frozen-grid diagnostic only')
    p.add_argument('--evaluate',action='store_true')
    p.add_argument('--diagnostics',action='store_true')
    p.add_argument('--grid-reference',help='Matched fresh Track D P2 run ID for drift diagnostics')
    p.add_argument('--without-adapter',action='store_true',help='Extra test sweep with the correction disabled')
    for key,v in dict(lr=.001,geo_lr=.0005,gate_lr=.0005,strength=.25,rc=0.,rg=0.,
                      gate_penalty=0.,coverage=.001,angular=.001).items():
        p.add_argument('--'+key.replace('_','-'),type=float,default=v)
    p.set_defaults(batch=512,width=128,chunk=2048)
    a=p.parse_args()
    if bool(a.fixed)!=(a.case=='R3-frozen-grid') or (a.fixed and not a.fixed.startswith('tracks-P2-'+a.split+'-')):
        p.error('Specify a matching P2 ID only for R3-frozen-grid')
    if a.width_d!=16 and a.case!='R7-width':
        p.error('Width sweep is R7-width only')
    if any(not math.isfinite(v) or v<0 for v in vars(a).values() if isinstance(v,float)):
        p.error('Invalid coefficient')
    return a


def main(a):
    guard()
    init=initial()
    reset(a.seed)
    D=dataset(a,a.split)
    scene=Trial(a,D,init)
    config={k:v for k,v in vars(a).items() if k not in ('evaluate','diagnostics','grid_reference','without_adapter')}
    cfg=dict(config=config,checkpoint=SHA,**records(D),
             source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
    tag='D-'+a.split+'-'+a.case+'-'+hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:16]
    folder=ROOT/tag
    folder.mkdir(parents=True,exist_ok=True)
    print(folder,flush=True)
    cfg.update(id=tag,command=sys.argv,grid_sha256=hashlib.sha256(
        scene.model.net.encoder.params.detach().cpu().numpy().tobytes()).hexdigest())
    write(folder/'config.json',cfg)
    D.trace=folder/'frames.jsonl'
    resume=folder/'resume.pt'
    first=0
    elapsed=0.
    history=[]
    if resume.exists():
        z=t.load(resume,map_location='cpu',weights_only=True)
        scene.model.load_state_dict(z['model'])
        scene.adapter.load_state_dict(z['adapter'])
        scene.opt.load_state_dict(z['opt'])
        if z['support'] is not None:
            scene.support.volume=z['support'].cuda()
        first,history,elapsed=z['k'],z['history'],z['seconds']
        random.setstate(z['rng'])
        t.cuda.set_rng_state(z['cuda'])
    if not scene.adaptive:
        verify(scene.model,init)
    if not history:
        history.append(dict(step=0,val=validate(scene),seconds=0.))
    t.cuda.reset_peak_memory_stats()
    start=sync()
    for k in range(first+1,a.steps+1):
        scene.step=k
        if scene.support and (k==101 or (k>101 and (k-101)%500==0)):
            scene.support.refresh(scene)
        for group in scene.opt.param_groups:
            group['lr']=group['base']*.1**((k-1)/a.steps)
        loss,i=batch(scene,D.ids['train'],k,scene.jitter)
        loss=loss+scene.penalty()
        update(loss,scene.opt)
        history.append(dict(step=k,frame=i,loss=loss.item(),**scene.stats))
        if k%INTERVAL==0 or k==a.steps:
            elapsed+=sync()-start
            save_frame(scene,folder,k)
            start=sync()
        if k in (10,50,100,300,1000,3000,12000,a.steps) or k%500==0:
            elapsed+=sync()-start
            guard()
            if not scene.adaptive:
                verify(scene.model,init)
            history[-1].update(val=validate(scene),seconds=elapsed)
            print(history[-1],flush=True)
            checkpoint(resume,dict(model=scene.model.state_dict(),adapter=scene.adapter.state_dict(),
                opt=scene.opt.state_dict(),history=history,k=k,seconds=elapsed,
                support=scene.support.volume if scene.support else None,
                rng=random.getstate(),cuda=t.cuda.get_rng_state()))
            write(folder/'history.json',history)
            start=sync()
    cfg.update(seconds=elapsed,peak_mib=t.cuda.max_memory_allocated()/2**20,
               adapter_params=sum(p.numel() for p in scene.adapter.parameters()))
    if a.diagnostics:
        from diagnostics_d import inspect
        write(folder/'diagnostics.json',inspect(scene))
    if a.evaluate and not (folder/'result.json').exists():
        score.evaluate(D,scene,cfg)
        assert [v['index'] for v in cfg['views']]==D.ids['test']
        write(folder/'result.json',cfg)
    if a.without_adapter:
        if not a.evaluate or scene.adaptive or not a.case.startswith('R'):
            raise ValueError('Disabling residuals requires --evaluate and an R variant')
        if not (folder/'disabled.json').exists():
            scene.bypass=True
            cfg.update(id=tag+'-disabled')
            score.evaluate(D,scene,cfg)
            write(folder/'disabled.json',cfg)


if __name__=='__main__':
    a=args()
    lock=acquire()
    main(a)
