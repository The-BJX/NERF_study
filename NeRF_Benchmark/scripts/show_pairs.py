"""Match cameras and reference pixels across archived runs before drawing comparisons."""
from show_motion import *
from show_charts import readable
from PIL import ImageChops
images=P('results/images')
log=[]
def pair(slug,title,items,updates=3000):
    ps=[p if isinstance(p,P) else images/p for _,p in items]
    common=sorted(set.intersection(*[{int(f.name) for f in p.iterdir() if f.is_dir() and f.name.isdigit()} for p in ps]))
    assert len(common)>=2,(slug,ps)
    ids=[common[i] for i in np.linspace(0,len(common)-1,min(24,len(common)),dtype=int)]
    frames=[]
    for v in ids:
        paths=[p/str(v) for p in ps]
        ref=Image.open(paths[0]/'gt.png').convert('RGB')
        for path in paths[1:]:
            other=Image.open(path/'gt.png').convert('RGB')
            assert ref.size==other.size and not ImageChops.difference(ref,other).getbbox(),(slug,path)
        im,d=canvas(title,f'Newcap V1    /    Test camera {v}    /    Fixed models after {updates:,} updates each',1120,630)
        w=1070//(1+len(items))
        for i,(name,path) in enumerate([('Reference',None)]+list(zip([r[0] for r in items],paths))):
            x=25+w*i
            label(d,(x,98),name,19,w-10,'white')
            place(im,ref if not path else Image.open(path/'rgb.png'),x,133,w-10,216)
            if path:place(im,Image.open(path/'error.png').point(lambda x:min(255,x*3)),x,370,w-10,216)
            else:
                label(d,(x,430),'Absolute error',19,w-10,'#ffce7c')
                label(d,(x,462),'× 3 per channel',17,w-10,'#ffce7c')
                label(d,(x,492),'Darker is closer',16,w-10,'white')
        d.rectangle((0,623,1119*(len(frames)+1)/len(ids),629),'#63e1ca')
        frames.append(frame(im))
    f=H/('paired_'+slug+'.gif')
    gif(f,frames,245)
    im.save(f.with_suffix('.png'))
    log.append([f.name,title,updates,' '.join(map(str,ids))]+[str(p) for p in ps])
    print(slug,flush=True)
def keys(pattern,n):
    out={}
    for f in E.glob(pattern+'/result.json'):
        r=json.loads(f.read_text())
        a=r['config']
        if a['steps']==n and a['seed']==206 and not a.get('scratch_as'):out[a['case']]=r['id']
    return out
if __name__=='__main__':
    a='newcap_v1-graph-128-3000-206-512'
    pair('01_models','How do different representations render the same view?', [('Classical NeRF',a.replace('graph','classic')),('Gaussian splatting',a),('Instant-NGP CUDA','newcap_v1-nv-128-3000-1337-65536'),('K-Planes field',a.replace('graph','ku'))])
    a+='-randbg'
    pair('02_rows','Changing the weight of the upper and lower rows',[('Uniform',a),('Upper emphasis',a+'-row-v1-0.5'),('Lower emphasis',a+'-row-v1--0.5')])
    pair('03_jitter','How does direction jitter affect an unfamiliar elevation?',[(readable[k+'1'],f'ce3-newcap_v1-{k}-1-206-3000') for k in ['A','M','H']])
    pair('04_hidden','Can training behind the visible surface help?',[('Jitter reference','ce3-newcap_v1-H-1-206-3000')]+[(k.title(),f'occ2-newcap_v1-{k}-206-3000') for k in ['color','density','both']])
    for slug,title,pattern,tags,n in [
    ('05_space','Where should density be discouraged?','transfer/tracks-*-newcap_v1-*','S0 S1 S5 S6',12000),
    ('06_transfer','Transferring different parts of the model','transfer/tracks-*-newcap_v1-*','P0 P2 P3 P6',3000),
    ('07_combined','Combining transfer and free-space constraints','transfer/tracks-*-newcap_v1-*','C1 C2 C3 C4',3000),
    ('08_residual','Adapting the frozen decoder with small corrections','track_d/D-newcap_v1-*','P2 R3 R7',12000)]:
        index=keys(pattern,n)
        pair(slug,title,[(readable[k],index[k]) for k in tags.split()],n)
    pair('09_continual','The third object after Lego and Pos3b',[(k,R/'continual'/f'E{i}-lego-pos3b-newcap_v1') for i,k in enumerate(['Frozen','Local updates','Inheritance','Replay','Gated replay'])],1000)
    pair('10_pretraining','What do the two source objects contribute?',[(k,f'track_f2_newcap_v1-206-F{i}') for i,k in enumerate(['Scratch','Chair + Materials','Geometry','Appearance','Designed pair']) for i in [[0,1,4,5,6][i]]])
    pair('11_direct','What happens when we supervise density directly?',[(k,f'track_g1_newcap_v1-G{i+1}') for i,k in enumerate(['Solid','Shell','Hybrid','Occupancy','Calibrated'])])
    with (R/'pairs.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['file','title','updates','cameras','a','b','c','d','e']);w.writerows(log)
