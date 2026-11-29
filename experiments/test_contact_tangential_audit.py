"""Check contact-relative velocity decomposition used by the slip audit."""
import unittest
from experiments.contact_tangential_audit import tangential_speed


class TangentialSpeedTest(unittest.TestCase):
    def test_normal_velocity_does_not_count_as_tangential(self):
        self.assertAlmostEqual(tangential_speed([0,0,-2],[0,0,3]),0.)
        self.assertAlmostEqual(tangential_speed([3,4,-2],[0,0,1]),5.)
        self.assertAlmostEqual(tangential_speed([3,4,-2],[0,0,-1]),5.)

    def test_zero_normal_is_rejected(self):
        with self.assertRaises(ValueError):tangential_speed([1,0,0],[0,0,0])


if __name__=='__main__':unittest.main()
