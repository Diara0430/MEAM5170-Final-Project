import math
import unittest
from experiments.analyze_contact_parameter_sensitivity import validate_effective
from experiments.analyze_timestep_exploration import validate_launches

class ContactSensitivityTests(unittest.TestCase):
    def test_friction_and_time_constant(self):
        base=[1.,1.,.02,.02]
        validate_effective([.75,.75,.02,.02],base,.75,None)
        validate_effective([1.,1.,.012,.012],base,1.,.012)

    def test_invalid_effective_parameters_rejected(self):
        base=[1.,1.,.02,.02]
        with self.assertRaises(ValueError):validate_effective([1.,1.,.02,.02],base,.75,None)
        with self.assertRaises(ValueError):validate_effective([math.nan,1.,.02,.02],base,1.,None)
        with self.assertRaises(ValueError):validate_effective(base,base,1.,math.nan)

    def test_launch_match_and_mismatch(self):
        values=[float(i) for i in range(13)]
        validate_launches({1.:values,2.:values.copy()})
        changed=values.copy();changed[3]+=.001
        with self.assertRaises(ValueError):validate_launches({1.:values,2.:changed})

    def test_missing_and_nonfinite_launch_rejected(self):
        values=[0.]*13
        with self.assertRaises(ValueError):validate_launches({1.:values})
        bad=values.copy();bad[0]=float('nan')
        with self.assertRaises(ValueError):validate_launches({1.:values,2.:bad})

if __name__=='__main__':unittest.main()
