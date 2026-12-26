import subprocess,sys,json,csv,re
from pathlib import Path
root=Path('experiments/transfer')
rows=[]
def job(scene,n,c,*extra):
    kind=extra[1] if '--transfer' in extra else c
    args=[sys.executable,'-u','scripts/transfer/tracks.py',c,scene,'--steps',str(n),'--evaluate',*extra]
    if kind.startswith('P') and kind!='P0':
        args+=['--sources','chair','materials','--presteps','500' if kind in ['P7','P8'] else '3000']
    print('BEGIN',scene,n,c,extra,flush=True)
    res=subprocess.run(args,stdout=subprocess.PIPE,text=True)
    print(res.stdout[-450:],flush=True)
    res.check_returncode()
    folder=root/re.findall(r'tracks-[PC][0-9]-[a-z0-9_]+-[0-9a-f]{16}',res.stdout)[0]
    rec=json.loads((folder/'result.json').read_text())
    hist=json.loads((folder/'history.json').read_text())
    assert len(hist)==n+1 and len(rec['views'])==len(rec['ids']['test'])
    row=dict(scene=scene,n=n,case=c if '--scratch-as' not in extra else 'scratch'+extra[1],parent=kind,id=folder.name,pre=rec['pretrain_seconds'],seconds=rec['seconds'],**rec['metrics'])
    for k in [0,10,50,100,300]:
        row['val'+str(k)]=hist[k]['val']
        row['time'+str(k)]=hist[k]['seconds']
    row['val']=hist[-1]['val']
    rows.append(row)
    with (root/'BC.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for stage in 'BC':
 for scene in ['newcap_v1','newcap_v2','lego_high']:
  for n in [300,3000]:
   if stage=='B':
    job(scene,n,'P0')
    for i in range(1,9):
        if i in [1,4,5,6]:job(scene,n,'P0','--scratch-as','P'+str(i))
        job(scene,n,'P'+str(i))
   else:
    candidates=[r for r in rows if r['case'] in ['P4','P5','P6','P7','P8'] and r['scene']==scene and r['n']==300]
    parent=max(candidates,key=lambda r:r['val'])['case']
    job(scene,n,'C0','--density','S5')
    for i in range(1,5):job(scene,n,'C'+str(i),'--transfer',parent)
