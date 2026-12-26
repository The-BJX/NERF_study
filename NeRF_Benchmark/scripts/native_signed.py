"""Signed-color analog for Gaussian splats, frozen centers, shape, and opacity."""
from show_train import b,args,t,math,random,background,Path,np,json,marks
import graph
import torch.nn.functional as F
from torch import nn
from utils.sh_utils import eval_sh
R=Path('experiments/native_port')
class Fit(graph.Graph):
    def draw(self,c,bg):
        g=self.g
        v=F.normalize(g.get_xyz-c.camera_center,dim=1)
        base=(eval_sh(3,g.get_features.transpose(1,2),v)+.5).clamp_min(0)
        if self.extra is not None:
            x=(g.get_xyz/self.s-self.D.mid)/(self.D.hi-self.D.lo).max()
            a=x[:,:,None]*self.freq
            y=t.cat([x,v,base,a.sin().flatten(1),a.cos().flatten(1)],1)
            base=(base+.15*self.extra(y).tanh()).clamp_min(0)
        return graph.render(c,g,self.pipe,bg,override_color=base)['render']
    def render(self,C):
        c=self.camera(C)
        _,o,z=super().render(C)
        return self.draw(c,self.bg).permute(1,2,0),o,z
def run(name):
    src=Path('experiments/showcase')/(name+'-gs_random')
    base=json.loads((src/'result.json').read_text())
    a=args(name,206);a.steps=6000
    D=b.dataset(a,name)
    assert D.ids==base['ids']
    v=D.ids['val'][0]
    time_limit=None
    for kind in ['residual','finetune']:
        tag='gs_'+kind
        p=R/(name+'-'+tag);p.mkdir(exist_ok=True)
        if (p/'result.json').exists():
            time_limit=json.loads((p/'result.json').read_text())['seconds'];continue
        D.cache.clear();D.trace=p/'loads.jsonl'
        b.reset(206)
        M=Fit(a,D);g=M.g
        z=t.load(src/'6000.pt',weights_only=True,map_location='cpu')
        assert z[0]==3
        g.active_sh_degree=3
        attrs=['_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity']
        for k,x in zip(attrs,z[1:]):setattr(g,k,nn.Parameter(x.cuda(),requires_grad=False))
        M.extra=None
        if kind=='residual':
            M.extra=nn.Sequential(nn.Linear(27,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,3)).cuda()
            nn.init.zeros_(M.extra[-1].weight);nn.init.zeros_(M.extra[-1].bias)
            M.freq=t.tensor([2.,4.,8.],device='cuda')*math.pi
            opt=t.optim.Adam(M.extra.parameters(),lr=.001)
        else:
            opt=t.optim.Adam([dict(params=[g._features_dc.requires_grad_(True)],lr=.00025),dict(params=[g._features_rest.requires_grad_(True)],lr=.0000125)])
        gt,mask=D.image(v,'val')
        def png(key,x):b.score.png(p/(key+'.png'),x.detach().cpu().numpy())
        png('ref',gt)
        with t.no_grad():
            gap=float((M.render(D.C[v])[0]-graph.Graph.render(M,D.C[v])[0]).abs().max())
            assert gap<1e-4,gap
        rec=dict(name=name,tag=tag,id='port_'+p.name,ids=D.ids,camera=v,history=[],frames=[],source=str(src/'6000.pt'),initial_gap=gap)
        b.reset(206);k=0;seconds=0.
        while k<1500 if time_limit is None else seconds<time_limit:
            start=b.sync()
            for _ in range(5):
                k+=1;i=random.choice(D.ids['train']);rec['frames'].append(i)
                ref,alpha=D.image(i,'train');bg=ref.new_tensor(background.color(206,6000+k))
                y=M.draw(M.camera(D.C[i]),bg)
                loss=(y-background.compose(ref,alpha,bg).permute(2,0,1)).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            seconds+=b.sync()-start
            if k in marks or (time_limit is not None and seconds>=time_limit):
                with t.no_grad():
                    rgb,op,depth=M.render(D.C[v])
                    png(f'{k}_rgb',rgb);png(f'{k}_alpha',op);png(f'{k}_error',3*abs(rgb-gt))
                    png(f'{k}_depth',t.where(op>.1,(depth-D.m['near'])/(D.m['far']-D.m['near']),0.))
                    rec['history'].append(dict(step=k,seconds=seconds,loss=float(loss),psnr=float(-10*(rgb-gt).square().mean().log10()),iou=float(((op>.5)&(mask>.5)).sum()/((op>.5)|(mask>.5)).sum()),bg=float(op[mask==0].mean())))
        assert time_limit is None or abs(seconds/time_limit-1)<.03
        time_limit=seconds
        rec.update(steps=k,seconds=seconds)
        for j,k0 in enumerate(attrs):
            if kind=='residual' or not k0.startswith('_features'):assert t.equal(getattr(g,k0).detach().cpu(),z[j+1])
        b.checkpoint(p/'final.pt',M.extra.state_dict() if M.extra else [g._features_dc,g._features_rest])
        b.score.evaluate(D,M,rec)
        for i in D.ids['test']:
            def path(key):return Path('results/images')/key/str(i)/'geom.npz'
            with np.load(path(base['id'])) as l,np.load(path(rec['id'])) as h:
                assert all(np.array_equal(l[x],h[x]) for x in ['depth','opacity'])
        b.write(p/'result.json',rec)
if __name__=='__main__':
    lock=b.acquire()
    for scene in ['newcap_v1','lego']:run(scene)
