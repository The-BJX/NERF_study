import subprocess,sys
from pathlib import Path
r=Path('experiments/showcase');r.mkdir(exist_ok=True)
import os
for name in os.getenv('SHOW_SCENES','newcap_v1 lego').split():
    for tag in sys.argv[1:]:
        if tag=='gs_rows' and name!='newcap_v1': continue
        p=r/f'{name}-{tag}'
        if (p/'result.json').exists():continue
        with (r/(p.name+'.log')).open('a') as f:
            rc=subprocess.call([sys.executable,'-u','scripts/show_train.py',name,tag],stdout=f,stderr=subprocess.STDOUT)
            print(p,rc,flush=True)
