"""Verify role isolation, completeness and all animation frame counts."""
from show_charts import *
def audit():
    results=[]
    for scene in scenes:
        tags=list(names) if scene=='newcap_v1' else [k for k in names if k not in ('classic','hash','ku','tu','ru','nu','gs_rows')]
        split=json.loads(P('datasets/splits',scene+'.json').read_text())
        frames=json.loads(P('datasets/processed',split['dataset'],'meta.json').read_text())['frames']
        split={k:[x['index'] for x in split[k]] for k in ['train','val','test']}
        group={}
        for tag in tags:
            folder=R/(scene+'-'+tag)
            r=json.loads((folder/'result.json').read_text())
            ids=r['ids']
            assert set(ids['train']+ids['val'])==set(split['train']+split['val'])
            assert ids['test']==split['test']==[v['index'] for v in r['views']]
            sets={k:{frames[i]['id'] for i in v} for k,v in ids.items()}
            assert len(set.union(*sets.values()))==sum(map(len,ids.values()))
            loaded={}
            for role,paths in map(json.loads,(folder/'loads.jsonl').open()):
                loaded.setdefault(role,set()).update(paths)
            assert loaded['train']==sets['train'] and loaded['test']==sets['test']
            assert loaded['val']=={frames[r['camera']]['id']}<=sets['val']
            if tag.startswith('gs'):assert loaded['init']==sets['train']
            if tag.startswith('nv'):assert loaded['native_manifest']==sets['train']
            else:assert len(r['frames'])==6000 and set(r['frames'])<=set(ids['train'])
            assert all(np.isfinite(x) for x in r['metrics'].values())
            assert len(r['history'])==38 and r['history'][-1]['step']==6000
            for row in r['history']:
                assert all(np.isfinite(x) for x in row.values())
                step=row['step']
                assert all((folder/f'{step}_{key}.png').is_file() for key in ['rgb','alpha','error','depth'])
                extra='points' if tag.startswith('gs') else 'sigma' if tag in ['scratch','jitter','P2','F6','G3','G3T','G5','G5T','F6T'] else None
                if extra:assert np.isfinite(np.load(folder/f'{step}_{extra}.npy')).all()
            group[tag]=r
            results.append(dict(scene=scene,tag=tag,loaded_train=len(loaded['train']),loaded_val=len(loaded['val']),loaded_test=len(loaded['test']),updates=r['steps'],snapshots=len(r['history']),status='passed'))
        for tags in [['gs_white','gs_random','gs_jitter'],['scratch','jitter','P2','F6','G3','G3T','G5','G5T','F6T']]:
            for k in tags[1:]:assert group[k]['frames']==group[tags[0]]['frames'],k
    dump('verification.csv',results)
    print('Verified',len(results),'runs')
def media():
    items=list(csv.DictReader((R/'catalog.csv').open(encoding='utf-8-sig')))
    for r in items:
        path=R/r['media']
        with Image.open(path) as im:
            assert im.n_frames==int(r['frames']),path
            im.seek(im.n_frames-1);im.load()
        if r['source']:assert (R/r['source']).exists()
    print('Verified',len(items),'media files')
if __name__=='__main__':audit();media()
