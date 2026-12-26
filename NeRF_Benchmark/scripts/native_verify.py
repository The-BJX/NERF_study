"""Check split access, frozen prefix, independent grids, artifacts and packaged media."""
from native_geo import *
import hashlib,gzip,msgpack,zipfile,sys
def sha(x):return hashlib.sha256(x).hexdigest()
def checkweights(f,decoder=None,grid=None):
    raw=msgpack.unpackb(gzip.open(f).read(),strict_map_key=False)['snapshot']['params_binary']
    assert len(raw)==23384064 and np.isfinite(np.frombuffer(raw,np.float16)).all(),f
    if decoder:assert sha(raw[:20480])==decoder,f
    if grid:assert sha(raw[20480:])==grid,f
def access(p,scene,ids,target=True):
    base,m=meta(scene)
    split=data(P('datasets/splits')/(scene+'.json'))
    assert [i['index'] for i in split['test']]==ids['test']
    assert sorted(i['index'] for role in ['train','val'] for i in split[role])==sorted(ids['train']+ids['val'])
    sets={k:{m['frames'][i]['id'] for i in v} for k,v in ids.items()}
    assert sum(map(len,ids.values()))==len(set.union(*sets.values()))
    seen={}
    for line in (p/'loads.jsonl').read_text().splitlines():
        key,names=json.loads(line)
        seen.setdefault(key,set()).update(names)
    for role,paths in seen.items():
        assert paths<=sets['train' if role in ('init','native_manifest') else role],p
    assert seen['train']==sets['train'],p
    if (p/'transforms.json').exists():
        assert seen['native_manifest']==sets['train']
        assert [int(P(f['file_path']).stem) for f in data(p/'transforms.json')['frames']]==ids['train']
    else:assert seen['init']==sets['train']
    if target:assert seen['test']==sets['test'] and len(seen['val'])==1,p
    else:assert not seen.get('test'),p
def audit():
    rows=[]
    for src in ['P2','F6','solid','shell','hybrid','occupancy','calibrated']:
        x=data(R/src/'result.json')
        assert len(set(x['grids']))==2
        for i,n in enumerate(x['sources']):
            p=R/src/n
            access(R/'hybrid'/n if src=='calibrated' else p,n,x['ids'][i],False)
            checkweights(p/'3000.ingp',x['decoder'],x['grids'][i])
    print('Verified 14 source snapshots',flush=True)
    for p,r in records():
        n,k=r['name'],r['tag']
        access(p,n,r['ids'])
        ref=data(P('experiments/showcase')/(n+'-gs_random')/'result.json')
        assert ref['ids']==r['ids'] and ref['camera']==r['camera']
        assert r['history'][-1]['step']==r['steps'] and all(np.isfinite(list(a.values())).all() for a in r['history'])
        assert [v['index'] for v in r['views']]==r['ids']['test']
        assert np.isfinite(list(r['metrics'].values())).all()
        if k.startswith('gs'):
            assert set(r['frames'])<=set(r['ids']['train'])
            if k in ['gs_residual','gs_finetune']:assert (p/'final.pt').is_file()
            else:
                assert r['frames']==ref['frames']
                assert all((p/f'{i}.pt').is_file() for i in [3000,6000])
        else:
            checkweights(p/'6000.ingp',r.get('inference_decoder'),r.get('final_grid'))
            checkweights(p/'3000.ingp')
            if k!='stock':
                base=data(R/(n+'-random')/'result.json')
                assert r['initial_grid']==base['initial_grid'] and r['initial_decoder']==base['initial_decoder']
                if 'source' in r:
                    assert data(P(r['source']).parents[1]/'result.json')['decoder']==r['start_decoder']
                if r.get('frozen') or k=='frozen_random':
                    assert r['start_decoder']==r['final_decoder']==r['inference_decoder'],p
        rows.append(dict(scene=n,variant=k,steps=r['steps'],train=len(r['ids']['train']),test=len(r['views']),snapshots=len(r['history']),status='passed'))
    assert len(rows)==76,len(rows)
    write(R/'verification.csv',rows)
    print('Checked',len(rows),'targets',flush=True)
def package():
    files=['index.html','README.md','results.csv','history.csv','views.csv','differences.csv','methods.csv','verification.csv','catalog.csv','sources.csv']
    with (R/'catalog.csv').open() as f:
        for row in csv.DictReader(f):
            path=row['path']
            with Image.open(R/path) as im:
                if path.endswith('.gif'):assert im.n_frames>=2
                im.seek(im.n_frames-1);im.load()
            files.append(path)
    assert {f.relative_to(R).as_posix() for f in (R/'movies').glob('*.gif')}=={p for p in files if p.endswith('.gif')}
    with zipfile.ZipFile(R/'Native_results.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for path in files:z.write(R/path,path)
    with zipfile.ZipFile(R/'Native_results.zip') as z:assert z.testzip() is None
    print('Portable archive checked',len(files))
if __name__=='__main__':
    if '--pack' in sys.argv:package()
    else:audit()
