from study import *
from study import restricted
import subprocess,shutil
variants=['base','constant','azimuth','angular','spatial','independent']
def check():
    from run import NGPModel
    t.manual_seed(206)
    net=NGPModel(t.zeros(3),t.ones(3),n_levels=3,log2_hash_size=10,max_res=64).cuda()
    with t.no_grad():
        net.head_density.weight.normal_()
        x=t.rand(64,3,device='cuda')
        d=t.nn.functional.normalize(t.randn_like(x),dim=-1)
        for v in ['spatial','independent']:
            c,s=restricted(net,x,d,v,-1)
            c2,s2=restricted(net,x,-d,v,-1)
            assert t.equal(s,s2) and s.std()>0
            assert t.equal(c,c2)==(v=='independent')
            if v=='spatial': t.testing.assert_close(c,net(x,d)[0])
    print('constraint checks passed',flush=True)
if __name__=='__main__':
    check()
    for split in sys.argv[1:]:
        for v in variants:
            for mode in ['train','test']:
                if shutil.disk_usage('.').free < 6*2**30:raise RuntimeError('disk')
                cmd=[sys.executable,str(ROOT/'scripts/study.py'),mode,split,'--variant',v,'--chunk','2048']
                if mode=='test':cmd+=['--fresh','--baseline-only']
                log=ROOT/f'{split}-{v}-{mode}.log'
                with log.open('a') as f:
                    subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
                print(split,v,mode,round(shutil.disk_usage('.').free/2**30,2),flush=True)
