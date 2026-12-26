"""Explicit D1 checks, separate from training. Requires CUDA and local Newcap data."""
import gc
from types import SimpleNamespace
import torch as t
from experiment import Trial, initial, verify, reset, dataset, acquire, CASES, Scene, restore
from learning import batch,update


def run():
    init=initial()
    a=SimpleNamespace(split='newcap_v1',seed=206,width=128,batch=512,chunk=2048,
        strength=.25,lr=.001,gate_lr=.0005,geo_lr=.0005,width_d=16)
    D=dataset(a,a.split)
    reset(206)
    ref=Scene(a,D,'P2')
    restore(ref.model,init)
    state=t.cuda.get_rng_state()
    refs={}
    for jitter in (False,True):
        reset(206)
        t.cuda.set_rng_state(state)
        ref.model.zero_grad(set_to_none=True)
        error,i=batch(ref,D.ids['train'],1,jitter)
        error.backward()
        refs[jitter]=(error.item(),i,ref.model.net.encoder.params.grad.clone(),t.cuda.get_rng_state())
    for case in CASES:
        if case=='R3-frozen-grid':
            continue
        a.case=case
        reset(206)
        scene=Trial(a,D,init)
        assert t.equal(state,t.cuda.get_rng_state())
        assert t.equal(scene.model.net.encoder.params,ref.model.net.encoder.params)
        with t.no_grad():
            o,d,n,f=scene.rays(D.C[D.ids['train'][0]],t.arange(32,device='cuda'))
            x=o+d*((n+f)/2)[:,None]
            rgb,s=scene.predict(x,d,False)
            assert t.equal(scene.predict(x,-d,False)[1],s)
            if case!='R0-random':
                c0,s0=ref.model(x,d)
                t.testing.assert_close(rgb,c0,atol=2e-5,rtol=2e-5)
                t.testing.assert_close(s,s0,atol=2e-5,rtol=2e-5)
        loss,i=batch(scene,D.ids['train'],1,scene.jitter)
        value,j,grad,rng=refs[scene.jitter]
        assert i==j and t.equal(rng,t.cuda.get_rng_state())
        update(loss,scene.opt)
        if case!='R0-random':
            assert abs(loss.item()-value)<2e-5
            t.testing.assert_close(scene.model.net.encoder.params.grad,grad,atol=2e-6,rtol=2e-4)
        if case in ('R3','R7','R5'):
            assert scene.adapter.color[0].weight.grad.abs().max()==0
            assert scene.adapter.color[-1].weight.grad.abs().max()>0
        loss,_=batch(scene,D.ids['train'],2,scene.jitter)
        update(loss,scene.opt)
        if case in ('R3','R7','R5'):
            assert scene.adapter.color[0].weight.grad.abs().max()>0
        if not scene.adaptive:
            verify(scene.model,init)
        print(case,'passed')
        del scene,loss
        gc.collect()


if __name__=='__main__':
    lock=acquire()
    run()
