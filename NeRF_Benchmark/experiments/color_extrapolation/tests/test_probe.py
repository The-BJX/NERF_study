"""CPU checks, including a deliberately view-dependent density model."""
import sys
from pathlib import Path
import unittest
from types import SimpleNamespace
import torch as t

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'scripts'))
sys.path.insert(0,str(root.parents[1]/'repos/BJX/nerf_lab'))
from probe import elevation, rotate, support, confidence, moments, isolate, checked
from common.volume import render_rays


class Toy(t.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin0=t.nn.Identity()
        self.hidden=[]
        self.head_color=t.nn.Linear(6,3,bias=False)
        with t.no_grad():
            self.head_color.weight.copy_(t.cat([t.eye(3),t.eye(3)],1))

    def features(self,x):
        return x

    def dir_enc(self,d):
        return d+1

    def forward(self,x,d):
        rgb=self.head_color(t.cat((x,d+1),-1).relu()).sigmoid()
        return rgb,2+d[:,2:3]


class IsolationTests(unittest.TestCase):
    def test_direction(self):
        d=t.tensor([[1.,0.,0.]])
        for up in [-1,1]:
            r=rotate(d,-.5,up)
            t.testing.assert_close(r.norm(dim=-1),t.ones(1))
            t.testing.assert_close(elevation(r,up),t.tensor([-.5]))
            self.assertGreater(float(r[0,0]),0)

    def test_support(self):
        x=t.zeros(1,3)
        d=t.tensor([[1.,0.,0.]])
        ids,gap=support(x,d,t.tensor([[1.,0.,0.],[-1.,0.,0.]]),1)
        self.assertEqual(ids.item(),1)
        self.assertEqual(confidence(gap,10).item(),1)
        with self.assertRaises(RuntimeError):
            checked(x,x+1,'density',{})

    def test_depth(self):
        m=moments(t.tensor([[.25,.25]]),t.tensor([[1.,3.]]))
        self.assertEqual(m['depth'].item(),1)
        self.assertEqual(m['normalized'].item(),2)
        self.assertEqual(m['variance'].item(),1)

    def test_color_only(self):
        net=Toy()
        rays=(t.zeros(2,3),t.tensor([[1.,0.,0.],[0.,1.,0.]]),t.zeros(2),t.ones(2))
        def call(o,d,n,f,fit):
            return render_rays(net,o,d,n,f,32,16,fit,model_fine=net)
        # Substitute the synchronization clock only. The renderer runs on CPU.
        from unittest.mock import patch
        import time
        centers=t.tensor([[0.,0.,1.],[1.,0.,1.],[0.,1.,1.],[-1.,0.,1.]])
        errors={}
        with patch.dict(sys.modules,{'run':SimpleNamespace(sync=time.perf_counter)}):
            images,maps=isolate(SimpleNamespace(models=[net],call=call),rays,centers,
                                t.tensor([-.6,-.4]),1,[4],[20],errors,{})
        self.assertFalse(t.allclose(images['project'],images['baseline']))
        self.assertEqual(errors['shared_sigma'],0)
        self.assertEqual(errors['shared_weights'],0)
        self.assertEqual(errors['shared_normalized'],0)
        self.assertEqual(errors['shared_x'],0)
        t.testing.assert_close(maps['opacity'],call(*rays,False)['acc'].flatten())


if __name__=='__main__':
    unittest.main()
