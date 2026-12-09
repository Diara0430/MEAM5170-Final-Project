"""Checks the sensitivity interventions stay isolated to the requested model."""
import unittest
import numpy as np
from experiments.contact_model_workflow import configure
from scene_setup.scene import build_scene

class ContactModelWorkflowTest(unittest.TestCase):
    def test_variants_are_isolated(self):
        for shape in ('box','ball'):
            control=build_scene(shape)
            friction=control.geom_friction.copy();solref=control.geom_solref.copy()
            dt=control.opt.timestep
            for setting,scale in (('baseline',1.),('noslip5',1.),('stiff_dt05',1.),('friction075',.75),('friction125',1.25)):
                model=build_scene(shape);ids=configure(model,setting)
                self.assertTrue(np.allclose(model.geom_friction[ids,0],friction[ids,0]*scale))
                self.assertEqual(model.opt.noslip_iterations,5 if setting=='noslip5' else 0)
                self.assertAlmostEqual(model.opt.timestep,.0005 if setting=='stiff_dt05' else dt)
                if setting=='stiff_dt05':self.assertTrue(np.allclose(model.geom_solref[ids,0],.01))
                else:self.assertTrue(np.allclose(model.geom_solref,solref))
                outside=sorted(set(range(model.ngeom))-set(ids))
                self.assertTrue(np.allclose(model.geom_friction[outside],friction[outside]))
                self.assertTrue(np.allclose(model.geom_solref[outside],solref[outside]))

if __name__=='__main__':unittest.main()
