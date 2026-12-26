"""Repeat g_reset's reliable-background control with the long schedule."""
import torch as t, random, background
from common.volume import sample_stratified,sample_pdf,integrate
def tau_batch(scene,k):
    D,m=scene.D,scene.model
    i=random.choice(D.ids['train'])
    gt,mask=D.image(i,'train')
    safe=t.nn.functional.max_pool2d(mask[None,None],3,1,1).flatten()==0
    fg=t.where(mask.flatten()>.5)[0]
    ix=t.cat([fg[t.randint(len(fg),(256,),device='cuda')],t.randint(D.w*D.h,(256,),device='cuda')])
    bg=gt.new_tensor(background.color(206,k))
    a=mask.flatten()[ix]
    target=background.compose(gt.reshape(-1,3)[ix],a,bg)
    o,d,n,f=scene.rays(D.C[i],ix)
    with t.no_grad():
        tc=sample_stratified(n,f,32,True)
        coarse=integrate(m,o,d,tc,bg,0.)
        mid=.5*(tc[:,1:]+tc[:,:-1])
        ts=t.cat([tc,sample_pdf(mid,coarse['weights'][:,:-1],16)],1).sort(1).values
    sigma=None
    def field(x,v):
        nonlocal sigma
        rgb,sigma=m(x,v)
        return rgb,sigma
    out=integrate(field,o,d,ts,bg,0.)
    tau=(sigma.reshape_as(ts)[:,:-1]*ts.diff()).sum(1)
    penalty=t.where(safe[ix],tau,(out['acc'].flatten()-a).square())
    return (out['rgb']-target).square().mean()+.1*penalty.mean(),i
