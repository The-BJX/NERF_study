"""G2 factorial. Launch in NeRF_Benchmark. No changes to historical checkpoints."""
import run_g as pre
import g_reset as trainer
from g_source import b,t,Path,load,restore,setup as original_setup
import torch.nn.functional as F
R=Path('experiments/track_g2')
audit=Path('experiments/g_audit')
def cells():
    for name in trainer.targets:
        for tag in ['G3','D','I','DI','F6','G5']:
            for loss in ['mse','tau']:
                yield name,tag,loss
def folder(name,tag,loss):
    return (R if tag in ['D','I','DI'] else audit)/f'{name}-{tag}-{loss}'

def pretrain():
    if (R/'I/initial.pt').exists(): return
    banks=[pre.pool(k) for k in ['geometry','appearance']]
    rng=t.Generator(device='cuda').manual_seed(207)
    # Frozen random grid represents the actual distribution at fresh coordinates.
    b.reset(206)
    anchor=original_setup('f_geometry','G3').model.net.encoder.requires_grad_(False)
    base=pre.objective
    def regularized(m,bank,mode):
        loss=base(m,bank,'G3')
        x=t.rand((512,3),generator=rng,device='cuda')
        h=anchor(x)
        raw=m.net.head_density(m.hidden(h,x.new_tensor([1.,0.,0.]).expand_as(x)))
        # Log density retains gradients even at very low extinction.
        log_s=F.softplus(raw).clamp_min(1e-20).log()
        return loss+.01*F.smooth_l1_loss(log_s,t.full_like(log_s,-4.605170186))
    pre.root=R
    pre.objective=regularized
    try: pre.train('I',banks)
    finally: pre.objective=base

def setup(name,tag):
    scene=original_setup(name,'G3' if tag in ['D','I','DI'] else tag)
    if tag in ['I','DI']: restore(scene.model,load(R/'I/initial.pt')['weights'])
    if tag in ['D','DI']:
        # Mask both sample passes, including training, evaluation and tau.
        def restrict(m,inputs,output):
            x=inputs[0]
            u=(x-m.net.norm_offset)*m.net.norm_scale
            keep=((u>=0)&(u<=1)).all(-1,keepdim=True)
            rgb,s=output
            assert s.shape==keep.shape
            return rgb,s*keep
        scene.model.register_forward_hook(restrict)
    return scene

if __name__=='__main__':
    lock=b.acquire()
    R.mkdir(exist_ok=True)
    pretrain()
    trainer.R=R
    trainer.setup=setup
    for name in trainer.targets:
        for tag in ['DI','D','I']:
            for mode in ['tau','mse']:
                trainer.fit(name,tag,mode)
