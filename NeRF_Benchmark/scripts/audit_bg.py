import json,random,torch
from pathlib import Path as P
root=P('experiments/random_bg')
out={}
for p in sorted((root/'metrics').glob('*.json')):
 r=json.loads(p.read_text())
 if r['status']!='done':continue
 c=r['config']; ck=P(r['checkpoint'])
 s=json.loads(P('datasets/splits',c['split']+'.json').read_text())
 ids={k:[x['id'] for x in s[k]] for k in ['train','test','val']}
 assert not set(ids['train']).intersection(ids['test']+ids['val'])
 test=[x['id'] for x in r.get('views',[])]
 assert test==(ids['test'] if c['steps']>300 else [])
 log=ck/'frame_loads.jsonl'
 data={}
 if log.exists():
  for line in log.read_text().splitlines():
   k,v=json.loads(line);data.setdefault(k,[]).extend(v)
  assert set(data.get('test',[]))==set(test)
  assert set(data.get('val',[]))<=set(ids['val'])
  if c['method']=='graph':assert data['init']==ids['train']
  train=data.get('native_manifest',data.get('train',[]))
  source='runtime'
 elif c['method']=='nv':
  files=json.loads((ck/'transforms.json').read_text())['frames']
  assert [int(P(x['file_path']).stem) for x in files]==[x['index'] for x in s['train']]
  train=ids['train'];source='saved native input manifest'
 else:
  rng=random.Random(c['seed'])
  train=list(dict.fromkeys(rng.choice(ids['train']) for _ in range(r['step'])))
  state=torch.load(ck/'resume.pt',map_location='meta',weights_only=False)
  assert rng.getstate()==state['rng'],p
  source='replayed choices verified against saved Python RNG'
 assert train and set(train)<=set(ids['train']),p
 out[r['id']]=dict(source=source,train=train,test=test,events=data,graph_init=ids['train'] if c['method']=='graph' else None)
print(len(out),'verified')
(root/'frame_ids.json').write_text(json.dumps(out,indent=1))
