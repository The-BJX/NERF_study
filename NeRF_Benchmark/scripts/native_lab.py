"""Paired interventions on the official Instant-NGP CUDA renderer, local research build."""
from run_f2 import b,args,Path as P,torch as t,json
from show_train import marks
import background,sys,hashlib,math,random,numpy as np
import os,nv
sys.path.insert(0,str((P('environments')/os.getenv('PORT_BUILD','native_lab')).resolve()))
import pyngp
R=P('experiments/native_port')
R.mkdir(exist_ok=True)
seeds={'P2':['chair','materials'],'F6':['f_geometry','f_appearance']}
def sha(data):return hashlib.sha256(data).hexdigest()
def block(B,i):return sha(B.lab_block(i))
def setup(name,p,tag):
    p.mkdir(parents=True,exist_ok=True)
    a=args(name,206);a.random_bg=tag!='white'
    b.reset(206)
    D=b.dataset(a,name)
    D.trace=p/'loads.jsonl'
    m=nv.Native(a,D,p)
    B=m.b
    B.jit_fusion=False
    assert not B.jit_fusion
    B.nerf.training.random_bg_color=False
    B.lab_set(0.,0,0.)
    imgs=json.loads((p/'transforms.json').read_text())['frames']
    assert [int(P(x['file_path']).stem) for x in imgs]==D.ids['train']
    assert not set(D.ids['train'])&set(D.ids['test'])
    return m
def step(m,k,tag,local=None):
    B=m.b
    ang=random.Random(f'jitter:206:{k}').uniform(-math.pi/12,math.pi/12)*(-1 if m.D.real else 1) if 'jitter' in tag else 0.
    pen=2 if 'tau' in tag else 1 if 'mask' in tag else 3 if 'free' in tag else 0
    B.lab_set(ang,pen,.5 if tag=='rows' else 0.)
    B.background_color=[*(background.color(206,k) if tag!='white' else [1.]*3),1.]
    B.train(65536)
    assert B.training_step==(local or k)
def shot(m,p,k,elapsed):
    D=m.D;v=D.ids['val'][0]
    gt,mask=D.image(v,'val')
    rgb,op,z=m.render(D.C[v])
    for suffix,x in [('rgb',rgb),('alpha',op),('error',3*abs(rgb-gt)),('depth',t.where(op>.1,(z-D.m['near'])/(D.m['far']-D.m['near']),0.))]:
        b.score.png(p/f'{k}_{suffix}.png',x.cpu().numpy())
    b.score.png(p/'ref.png',gt.cpu().numpy())
    row=dict(step=k,seconds=elapsed,loss=m.b.loss,psnr=float(-10*(rgb-gt).square().mean().log10()),iou=float(((op>.5)&(mask>.5)).sum()/((op>.5)|(mask>.5)).sum()),bg=float(op[mask==0].mean()))
    assert all(math.isfinite(x) for x in row.values())
    return row
def check():
    p=R/'verify'
    m=setup('newcap_v1',p/'first','random')
    n=setup('newcap_v1',p/'second','random')
    B=m.b;C=n.b
    print('layout',B.n_params(),B.n_encoding_params(),len(B.lab_block(0)),flush=True)
    for j in range(1,21):step(m,j,'random')
    prev=block(C,2)
    C.lab_copy(B,True)
    assert block(C,0)==block(B,0) and block(C,1)==block(B,1) and block(C,2)==prev
    C.lab_copy(B,False)
    C.shall_train_network=False
    x=block(C,0);y=block(C,1)
    for j in range(1,41):step(n,j,'mask_jitter')
    print('freeze',x==block(C,0),y==block(C,1),prev!=block(C,2),flush=True)
    assert x==block(C,0) and prev!=block(C,2)
    b.write(p/'passed.json',dict(matrix=len(B.lab_block(0))//2,grid=len(B.lab_block(2))//2,ema_equal=y==block(C,1)))
def pre(tag):
    p=R/tag
    if (p/'result.json').exists():return
    models=[setup(n,p/n,'random') for n in seeds[tag]]
    rec=dict(method=tag,sources=seeds[tag],steps=3000,ids=[m.D.ids for m in models],history=[])
    elapsed=0
    start=b.sync()
    for k in range(1,3001):
        i=(k-1)%2
        m=models[i];other=models[1-i]
        if k>1:m.b.lab_copy(other.b,True)
        step(m,k,'random',(k+1)//2)
        if k in marks:
            elapsed+=b.sync()-start
            old=block(other.b,2)
            other.b.lab_copy(m.b,True)
            assert old==block(other.b,2) and block(other.b,0)==block(m.b,0)
            rec['history'].append([shot(u,p/n,k,elapsed) for n,u in zip(seeds[tag],models)])
            if k in (1000,3000):
                for n,u in zip(seeds[tag],models):u.b.save_snapshot(str((p/n/f'{k}.ingp').resolve()),False)
            start=b.sync()
    rec.update(seconds=elapsed,decoder=block(m.b,1),grids=[block(u.b,2) for u in models])
    assert len(set(rec['grids']))==2
    b.write(p/'result.json',rec)
def target(name,tag):
    p=R/(name+'-'+tag)
    if (p/'result.json').exists():return
    m=setup(name,p,tag);B=m.b
    r=dict(id='port_'+p.name,name=name,tag=tag,camera=m.D.ids['val'][0],ids=m.D.ids,history=[],steps=6000,batch=65536,background_seed=206,seed=1337,initial_grid=block(B,2),initial_decoder=block(B,0))
    parent=tag.split('_')[0]
    freeze=False
    if parent in seeds:
        prev=pyngp.Testbed(pyngp.TestbedMode.Nerf)
        f=R/parent/seeds[parent][0]/'3000.ingp'
        prev.jit_fusion=False
        prev.load_snapshot(str(f.resolve()))
        assert block(prev,1)==json.loads((R/parent/'result.json').read_text())['decoder']
        B.lab_copy(prev,False)
        freeze='tune' not in tag
        B.shall_train_network=not freeze
        assert block(B,0)==block(prev,1) and block(B,2)==r['initial_grid']
        r.update(source=str(f),frozen=freeze)
    if tag=='frozen_random':
        B.shall_train_network=False;freeze=True
    r['start_decoder']=block(B,0)
    elapsed=0;start=b.sync()
    for k in range(1,6001):
        step(m,k,tag)
        if k in marks:
            elapsed+=b.sync()-start
            if freeze:assert block(B,0)==r['start_decoder']
            row=shot(m,p,k,elapsed)
            r['history'].append(row)
            b.write(p/'progress.json',r)
            if k in (300,3000,6000):print(name,tag,row,flush=True)
            if k in (3000,6000):B.save_snapshot(str((p/f'{k}.ingp').resolve()),False)
            start=b.sync()
    r.update(seconds=elapsed,final_decoder=block(B,0),inference_decoder=block(B,1),final_grid=block(B,2))
    assert r['initial_grid']!=r['final_grid']
    b.score.evaluate(m.D,m,r)
    assert [v['index'] for v in r['views']]==m.D.ids['test']
    b.write(p/'result.json',r)
if __name__=='__main__':
    lock=b.acquire();b.guard()
    job=sys.argv[1:]
    if job==['check']:check()
    elif len(job)==1:pre(job[0])
    else:target(*job)
