import sys,subprocess,time
from pathlib import Path as P
r=P('experiments/native_port')
r.mkdir(exist_ok=True)
native='random jitter mask mask_jitter tau tau_jitter free white frozen_random P2 F6 P2_tune F6_tune P2_mask_jitter F6_mask_jitter'.split()
def run(args,script='native_lab'):
    name='-'.join(args)
    if (r/name/'result.json').exists():return
    start=time.time()
    with (r/(name+'.log')).open('a') as out:
        code=subprocess.call([sys.executable,'-u','scripts/'+script+'.py',*args],stdout=out,stderr=subprocess.STDOUT)
    print(name,code,round(time.time()-start,2),flush=True)
if __name__=='__main__':
    for src in ['P2','F6']:run([src])
    for tag in native+['rows']:
        for name in ['newcap_v1','lego']:
            if tag=='rows' and name=='lego':continue
            run([name,tag])
