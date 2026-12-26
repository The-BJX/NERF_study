"""Measure decoder behavior before target optimization, on validation views only."""
from run_g import root,b,t,args,restore,targets,Path
from run_f2 import fixed
import csv
@t.no_grad()
def measure(tag,target):
    a=args(target,206)
    D=b.dataset(a,target)
    b.reset(206)
    scene=b.Scene(a,D,'P2')
    m=scene.model
    if tag!='F0':
        path=fixed[tag] if tag in fixed else root/tag/'initial.pt'
        restore(m,t.load(path,map_location='cpu',weights_only=True)['weights'])
    x=D.mid[None]
    density=float(m.sigma(x)/m.net.norm_scale)
    fg,bg=[],[]
    for i in D.ids['val'][:4]:
        mask=D.image(i,'val')[1]>.5
        acc=scene.render(D.C[i])[1]
        fg.append(float(acc[mask].mean()))
        bg.append(float(acc[~mask].mean()))
    return [tag,target,density,sum(fg)/4,sum(bg)/4]
if __name__=='__main__':
    lock=b.acquire()
    with (root/'initial_opacity.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['method','target','normalized_center_density','fg_opacity','bg_opacity'])
        for target in targets:
            for tag in ['F0','F1','F6','G1','G2','G3','G4','G5']:
                w.writerow(measure(tag,target))
