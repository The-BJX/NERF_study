"""Render archived, object-specific fits without any updates."""
from run_f2 import b,args,torch as t
from show_archive import *
import score
lock=b.acquire()
with t.no_grad():
    for f in sorted(E.glob('track_e/1000/*/fit.pt')):
        k=f.parent.name
        name=k.split('-')[-1]
        a=args(name,206)
        D=b.dataset(a,name)
        dest=R/'continual'/k
        D.trace=R/'continual_loads.jsonl'
        s=b.Scene(a,D,'P2')
        s.model.load_state_dict(t.load(f,map_location='cpu',weights_only=True)['model'])
        for i in np.linspace(0,len(D.ids['test'])-1,16,dtype=int):
            v=D.ids['test'][i]
            out=dest/str(v)
            if (out/'error.png').exists():continue
            out.mkdir(parents=True,exist_ok=True)
            gt=D.image(v,'test')[0]
            rgb,op,_=s.render(D.C[v])
            for key,x in [('gt',gt),('rgb',rgb),('alpha',op),('error',(rgb-gt).abs())]:
                score.png(out/(key+'.png'),x.cpu().numpy())
        print(sweep(dest)[:2],flush=True)
