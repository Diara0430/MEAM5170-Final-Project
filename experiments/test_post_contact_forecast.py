"""Tests for latency and constant-velocity fitting in the shadow observer."""
import unittest
import numpy as np
from experiments.post_contact_forecast import DelayedPosition


class DelayedPositionTest(unittest.TestCase):
    def test_fit_uses_only_delivered_frames(self):
        a=DelayedPosition(np.random.default_rng(1),.04,0.)
        b=DelayedPosition(np.random.default_rng(2),.04,0.)
        for i in range(6):
            t=i*.02
            point=np.array([t,2*t,0.])
            a.sample(t,point)
            b.sample(t,point if t<=.06+1e-9 else point+100.)
        self.assertAlmostEqual(a.frames[-1][0],.06)
        np.testing.assert_allclose(a.predict(.15),[.15,.30,0.],atol=1e-12)
        np.testing.assert_allclose(a.predict(.15),b.predict(.15),atol=1e-12)

    def test_too_few_delivered_frames_and_out_of_order(self):
        track=DelayedPosition(np.random.default_rng(1),.04,0.)
        track.sample(0.,[0,0,0]);track.sample(.02,[0,0,0])
        self.assertIsNone(track.predict(.1))
        with self.assertRaises(ValueError):
            track.sample(.02,[0,0,0])


if __name__=='__main__':unittest.main()
