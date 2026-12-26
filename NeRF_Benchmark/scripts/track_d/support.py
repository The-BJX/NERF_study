"""Detached training-camera depth support cached by voxel and elevation bin."""
import math
import torch as t
import torch.nn.functional as F
from density import lattice


def elevation(v):
    return t.atan2(v[:,2],v[:,:2].norm(dim=-1))


def rotate(v,delta):
    a=(elevation(v)+delta).clamp(-math.pi/2,math.pi/2)
    b=t.atan2(v[:,1],v[:,0])
    return t.stack([a.cos()*b.cos(),a.cos()*b.sin(),a.sin()],1)


class Support:
    def __init__(self,D):
        self.D=D
        self.volume=None
        self.bins=t.linspace(-math.pi/2,math.pi/2,19,device=D.lo.device)

    @t.no_grad()
    def refresh(self,scene):
        D=self.D
        x=lattice(D,32)
        votes=x.new_zeros(len(x),len(self.bins))
        # Use the unadapted P2 decoder on the current grid to avoid gate recursion.
        scene.bypass=True
        try:
            for i in D.ids["train"]:
                C=D.C[i]
                _,a,z=scene.render(C)
                mask=D.image(i,"train")[1].reshape_as(a)
                diff=x-C[:3,3]
                uv=diff@C[:3,:3]@D.K.T
                u,v=(uv[:,:2]/uv[:,2:].clamp_min(1e-6)).floor().long().T
                valid=(uv[:,2]>0)&(u>=0)&(v>=0)&(u<D.w)&(v<D.h)
                u,v=u.clamp(0,D.w-1),v.clamp(0,D.h-1)
                ok=valid&(mask[v,u]>.5)&(a[v,u]>.8)
                w=ok.float()*(-.5*((diff.norm(dim=1)-z[v,u])/(.04*D.rad))**2).exp()
                angle=elevation(diff*scene.model.axis)
                votes.add_(w[:,None]*(-.5*((angle[:,None]-self.bins)/math.radians(15))**2).exp())
        finally:
            scene.bypass=False
        new=(1-(-votes/3).exp()).T.reshape(1,len(self.bins),32,32,32)
        self.volume=new if self.volume is None else .5*(self.volume+new)

    @t.no_grad()
    def __call__(self,x,d):
        D=self.D
        coords=2*(x-D.lo)/(D.hi-D.lo)-1
        values=F.grid_sample(self.volume,coords.view(1,1,1,-1,3),align_corners=True)
        p=(elevation(d)/math.pi+.5)*(len(self.bins)-1)
        i=p.floor().long().clamp(0,len(self.bins)-2)
        a=values.reshape(len(self.bins),-1).T
        j=t.arange(len(i),device=x.device)
        return t.lerp(a[j,i],a[j,i+1],p-i)[:,None]
