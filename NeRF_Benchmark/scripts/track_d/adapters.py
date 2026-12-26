"""Decoder corrections. Inputs are canonical P2 hidden features."""
import torch as t
from torch import nn
from torch.nn import functional as F

CASES = """P2 P2-J P3-M P3-U Linear LoRA-8 R0-M R0-random R1 R1-density
R2 R2-original R3 R3-original R3-stop R3-frozen-grid R4-M R4-full R4-symmetric
R5 R5-constant R6 R6-gated R7 R7-R R7-angular R7-width""".split()


def zero(layer):
    for p in layer.parameters():
        nn.init.zeros_(p)
    return layer


def block(i, width, o):
    return nn.Sequential(nn.Linear(i,width),nn.SiLU(),zero(nn.Linear(width,o)))


class Adapter(nn.Module):
    def __init__(self, case, net, width=16):
        super().__init__()
        self.case = c = case
        self.geometry = c.startswith(("R0","R1","R2","R4"))
        if c not in CASES:
            raise ValueError(c)
        if c.startswith("P"):
            return
        if c=="Linear":
            self.color=zero(nn.Linear(64,3))
        elif c=="LoRA-8":
            self.color=nn.Sequential(nn.Linear(64,8,bias=False),zero(nn.Linear(8,64,bias=False)))
        elif c.startswith("R0"):
            self.shared=nn.Sequential(nn.Linear(64,16),nn.SiLU(),nn.Linear(16,4))
            if c=="R0-M":
                with t.no_grad():
                    W=t.cat([net.head_density.weight,net.head_color.weight])
                    b=t.cat([net.head_density.bias,net.head_color.bias])
                    down,_,up=self.shared
                    down.weight[:8].copy_(t.cat([W,-W]))
                    down.bias[:8].zero_()
                    up.weight.zero_()
                    I=t.eye(4,device=up.weight.device)
                    up.weight[:,:8].copy_(t.cat([I,-I],1))
                    up.bias.copy_(b)
        elif c.startswith("R1"):
            self.geo=block(1,16,1)
            self.color=block(4 if c=="R1-density" else 3,16,3)
        elif c=="R2":
            self.shared=nn.Sequential(nn.Linear(64,16),nn.SiLU())
            self.geo=zero(nn.Linear(16,1))
            self.color=zero(nn.Linear(16,3))
        elif c=="R2-original":
            self.shared=block(64,16,64)
        elif c.startswith("R4"):
            w=16 if c=="R4-full" else 8
            self.geo=block(64,w,1)
            self.color=block(64,w,3)
        else:
            self.color=block(64,width if c=="R7-width" else 16,64 if c=="R3-original" else 3)
            if c=="R5":
                self.gate=block(16,8,1)

    def correct(self, m, h, d, perturbed, strength, support=None):
        c,n=self.case,m.net
        ag=m.hidden(h,d.new_tensor([1.,0.,0.]).expand_as(d))
        ac=m.hidden(h,d)
        g,l=n.head_density(ag),n.head_color(ac)
        dg,dc=t.zeros_like(g),t.zeros_like(l)
        gate=t.ones_like(g)
        if c.startswith("R0"):
            # Replacement mapping, no skip path.
            return g,l,self.shared(ag)[:,:1],self.shared(ac)[:,1:],gate
        if c=="LoRA-8":
            z=F.relu(n.lin0(t.cat([h,n.dir_enc(d)],-1)))
            for layer in n.hidden[:-1]:
                z=F.relu(layer(z))
            dc=n.head_color(F.relu(n.hidden[-1](z)+self.color(z)))-l
        elif c.startswith("R1"):
            dg=self.geo(g)
            dc=self.color(t.cat([l,g.detach()],1) if c=="R1-density" else l)
        elif c=="R2-original":
            dg=F.linear(self.shared(ag),n.head_density.weight)
            dc=F.linear(self.shared(ac),n.head_color.weight)
        elif c=="R2":
            dg=self.geo(self.shared(ag))
            dc=self.color(self.shared(ac))
        elif c=="R3-original":
            dc=F.linear(self.color(ac),n.head_color.weight)
        elif not c.startswith("P"):
            if c.startswith("R4"):
                dg=self.geo(ag)
            if c=="R3-stop":
                ac=ac.detach()
            if c=="R7-R" and perturbed is not None:
                ac=m.hidden(h,perturbed)
            dc=self.color(ac)
            if c=="R5":
                gate=2*self.gate(h.detach()).sigmoid()
            if c=="R6-gated":
                gate=support
        return g,l,g+(1 if c=="R4-symmetric" else strength)*dg,l+gate*dc,gate
