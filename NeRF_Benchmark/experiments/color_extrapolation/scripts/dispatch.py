import subprocess,sys,time,datetime,shutil
from pathlib import Path
p=Path(__file__).resolve()
root=p.parents[1]/'overnight'
with (root/'LOG.md').open('a') as f:print(datetime.datetime.now(),'dispatch.py',*sys.argv[1:],file=f)
for s in sys.argv[1].split(','):
 for seed in sys.argv[3].split(','):
  for v in sys.argv[2].split(','):
   tag=f'ce3-{s}-{v[:-1]}-{v[-1]}-{seed}-{sys.argv[4]}'
   if (root/tag/'result.json').exists():continue
   if '--replay' not in sys.argv and datetime.datetime.now()+datetime.timedelta(seconds=int(sys.argv[4])*.06+75)>datetime.datetime(2026,12,20,9,26):sys.exit('cutoff')
   if shutil.disk_usage('.').free<8*2**30:sys.exit('disk guard')
   with (root/(tag+'.log')).open('a') as log:
    for retry in range(2):
     rc=subprocess.call([sys.executable,str(p.with_name('night.py')),s,v,seed,*sys.argv[4:]],stdout=log,stderr=subprocess.STDOUT)
     if not rc:break
     time.sleep(10)
   print(tag,rc,flush=True)
   if rc:sys.exit('check logs')
