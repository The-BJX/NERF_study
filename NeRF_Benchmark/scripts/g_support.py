"""Partition background ray optical thickness inside vs outside the source cube."""
from g_source import *
import csv
@t.no_grad()
def inspect(scene):
    D=scene.D
    rows=[]
    for i in D.ids['test']:
        mask=D.image(i,'test')[1]
        ids=t.where(mask.flatten()==0)[0]
        o,d,n,f=scene.rays(D.C[i],ids)
        pieces=[]
        for a,v,lo,hi in zip(*(r.split(1024) for r in (o,d,n,f))):
            delta=(hi-lo)[:,None]/256
            x=a[:,None]+v[:,None]*(lo[:,None]+delta*(t.arange(256,device='cuda')+.5))[...,None]
            inside=((x>=D.lo)&(x<=D.hi)).all(-1)
            dt=scene.model.sigma(x.reshape(-1,3)).reshape_as(inside)*delta
            ti=(dt*inside).sum(1)
            to=(dt*~inside).sum(1)
            pieces.append(t.stack([ti,to,-t.expm1(-ti),-t.expm1(-to),-t.expm1(-ti-to)],1))
        rows.append(t.cat(pieces).mean(0))
    return t.stack(rows).mean(0).tolist()
if __name__=='__main__':
    lock=b.acquire()
    with (R/'support.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scene','tag','tau_inside','tau_outside','opacity_inside_only','opacity_outside_only','opacity_combined'])
        for name in sources:
            for tag in tags:
                w.writerow([name,tag,*inspect(setup(name,tag,True))])
