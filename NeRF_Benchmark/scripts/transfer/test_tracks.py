"""Synthetic checks only. No datasets or experiment outputs required."""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch as t

from tracks import arguments
from density import Evidence
from fields import Radiance
from learning import episode_pools, optim, snapshot, restore


class Toy:
    real = False
    lo = t.tensor([-1.,-1.,1.])
    hi = t.tensor([1.,1.,3.])
    rad = 3**.5
    C = t.eye(4).repeat(5,1,1)
    K = t.tensor([[4.,0.,4.],[0.,4.,4.],[0.,0.,1.]])
    w = h = 8
    ids = dict(train=[0,1,2],val=[3],test=[4])
    frames = [dict(elevation=a) for a in (0,5,10,15,20)]

    def image(self,i,role):
        if role!="train" or i not in self.ids["train"]:
            raise AssertionError("Evidence read held-out view")
        return None,t.zeros(8,8)


class Checks(unittest.TestCase):
    def test_projection_and_unknown(self):
        ev=Evidence(Toy(),NS(march=12))
        ev.grid=t.zeros(1,1,1,8,8).expand(1,1,8,8,8)
        x=t.tensor([[0.,0.,2.],[0.,0.,-1.]])
        free,hidden,unused=ev.weights(x,t.ones(2,1,requires_grad=True))
        self.assertGreater(free[0].item(),0)
        self.assertEqual(hidden[0].item(),0)
        for weight in (free,hidden,unused):
            self.assertFalse(weight.requires_grad)
            self.assertEqual(weight[1].item(),0)
        ev.grid=t.full((1,1,8,8,8),20.)
        self.assertGreater(ev.weights(x,t.ones(2,1))[1][0].item(),.9)

    def test_episodes(self):
        for variant in ("P7","P8"):
            support,query=episode_pools(Toy(),variant,206)
            self.assertFalse(set(support)&set(query))
            self.assertEqual(set(support+query),set(Toy.ids["train"]))
            if variant=="P8":
                self.assertLess(max(support),min(query))

    def test_direction_and_fast_shapes(self):
        x=t.tensor([[.1,.2,2.]])
        for kind in ("P0","P3","P4","P5","P6","P7"):
            m=Radiance(Toy(),kind)
            with t.no_grad():
                m.net.head_density.weight.normal_()
            c,s=m(x,t.tensor([[1.,0.,0.]]))
            _,other=m(x,t.tensor([[0.,1.,0.]]))
            self.assertTrue(t.equal(s,other))
            (s.sum()+c.sum()).backward()
            if m.latent:
                self.assertIsNotNone(m.shape.grad)
                self.assertIsNotNone(m.texture.grad)

    def test_frozen_decoder_and_reset(self):
        m=Radiance(Toy(),"P2")
        state=snapshot(m,False)
        optim(m,.01,0)
        for name,p in m.named_parameters():
            self.assertEqual(p.requires_grad,m.fast(name))
        with t.no_grad():
            m.net.head_color.bias.add_(1)
        restore(m,state)
        self.assertTrue(t.equal(m.net.head_color.bias,state["net.head_color.bias"]))

    def test_c4_requires_prior(self):
        with patch.object(sys,"argv",["tracks","C4","lego_high","--transfer","P2","--sources","chair"]):
            with self.assertRaises(SystemExit):
                arguments()


if __name__=="__main__":
    unittest.main()
