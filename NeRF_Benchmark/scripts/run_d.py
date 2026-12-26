import sys,gc,csv,traceback
sys.path.insert(0,'scripts/track_d')
import experiment as e
import compare_d
from experiment import *
lock=acquire()
rows=[]
def save():
 with (ROOT/'D.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def load(p):return json.loads(p.read_text())
def job(split,n,name):
 global ref
 c,*opts=name.split()
 sys.argv=['scripts/track_d/experiment.py',c,split,'--steps',str(n),'--evaluate',*opts]
 if c=='R3-frozen-grid':
  r=next(r for r in csv.DictReader(open('experiments/transfer/BC.csv')) if r['case']=='P2' and r['scene']==split and int(r['n'])==n)
  sys.argv+=['--fixed',r['id']]
 if n==3000:
  sys.argv+=['--diagnostics']
  if c!='P2':sys.argv+=['--grid-reference',ref]
 print('START',split,n,name,flush=True)
 a=args()
 main(a)
 folder=max(ROOT.glob('D-'+split+'-'+c+'-*/config.json'),key=lambda p:p.stat().st_mtime_ns).parent
 r=load(folder/'result.json')
 assert r['config']['steps']==n and r['config']['case']==c and r['config']['width_d']==a.width_d
 if c=='P2':ref=folder.name
 sys.argv=['compare',ref,folder.name]
 compare_d.main()
 stats=load(folder/('vs-'+ref+'.json'))
 hist=load(folder/'history.json')
 if c!='R3-frozen-grid':
  assert r['grid_sha256']==load(ROOT/ref/'config.json')['grid_sha256']
  assert [h.get('frame') for h in hist]==[h.get('frame') for h in load(ROOT/ref/'history.json')]
 row=dict(split=split,n=n,name=name,id=folder.name,seconds=r['seconds'],val=hist[-1]['val'],**r['metrics'],**stats['timing'][folder.name])
 for angle in (5,15):
  q=[i for i in stats['pairs'] if i['pair'][2]==angle]
  for key in ['agreement','coverage','mae','strict','matched']:
   vals=[i['trial'][key]-i['base'][key] for i in q if i['trial'][key]!=None and i['base'][key]!=None]
   row[key+str(angle)]=100*sum(vals)/len(vals) if vals else None
 rows.append(row);save()
 gc.collect()
for split in ['newcap_v1','newcap_v2','lego_high']:
 for n in (300,3000):
  for name in CASES+['R7-width --width-d '+str(i) for i in (4,8,32)]:
   job(split,n,name)
for split in ['newcap_v1','newcap_v2','lego_high']:
 best=max((r for r in rows if r['n']==3000 and r['split']==split and r['name'].startswith('R') and r['name']!='R3-frozen-grid'),key=lambda r:r['val'])
 for name in dict.fromkeys(['P2','P2-J','R3','R7',best['name']]):job(split,12000,name)
