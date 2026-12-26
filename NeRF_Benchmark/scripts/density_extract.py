"""Inference only. Run from NeRF_Benchmark."""
from run_f2 import b,args,Path,json
from learning import restore
import numpy as np, torch as t, hashlib
root=Path('experiments/density')
root.mkdir(exist_ok=True)
N=256
def load(p):
    return t.load(p,map_location='cpu',weights_only=True)
@t.inference_mode()
def extract(name,tag,index):
    dest=root/(name+'_'+tag+'.npy')
    if dest.exists(): return
    source=name.startswith('f_')
    if source and tag.startswith('F'):
        path=Path('experiments/track_f')/tag/'pretrain.pt'
        z=load(path)
        assert z['k']==3000
        assert json.loads((path.parent/'sources.json').read_text())[index]['names']['train'][0].startswith(name+'/')
        state={**z['model'],**z['bank'][index]}
        assert all(t.equal(state[k],v) for k,v in load(path.parent/'initial.pt')['weights'].items())
    elif source:
        path=Path('experiments/track_g1')/tag/'initial.pt'
        z=load(path)
        state={**z['weights'],**z['grids'][index]}
    else:
        path=(Path('experiments/track_f2')/f'{name}-206-{tag}' if tag.startswith('F') else Path('experiments/track_g1')/f'{name}-{tag}')/'weights.pt'
        state=load(path)
    b.reset(206)
    a=args(name,206)
    D=b.dataset(a,name)
    m=b.Scene(a,D,'P2').model.eval()
    assert set(state)==set(dict(m.named_parameters()))
    restore(m,state)
    scale=m.net.norm_scale
    out=np.empty(N**3,np.float32)
    for i in range(0,len(out),65536):
        k=t.arange(i,i+65536,device='cuda')
        u=(t.stack([k%N,k//N%N,k//N//N],1).float()+.5)/N-.5
        x=D.mid+u*m.axis/scale
        out[i:i+65536]=(m.sigma(x)/scale).flatten().cpu().numpy()
    assert np.isfinite(out).all() and out.min()>=0
    meta=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),grid=index if source else None,axis=m.axis.tolist(),center=D.mid.tolist(),length=1/float(scale))
    dest.with_suffix('.json').write_text(json.dumps(meta))
    tmp=dest.with_suffix('.tmp.npy')
    np.save(tmp,out.reshape((N,)*3))
    tmp.replace(dest)
    print(dest.name,out.mean(),out.max(),flush=True)
if __name__=='__main__':
    lock=b.acquire()
    for j,name in enumerate(['f_appearance','f_geometry','newcap_v1','lego']):
        for tag in (['F6','F4' if j else 'F5'] if j<2 else ['F0','F1','F6','F4'])+['G3','G5','G1','G2','G4']:
            extract(name,tag,int(j==0 and tag!='F5'))
