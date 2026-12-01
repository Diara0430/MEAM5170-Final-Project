"""Decision clock modes (numpy only, no MuJoCo)."""
import os
import subprocess
import sys
import time
import unittest

from controllers import timing


class TimingTest(unittest.TestCase):
    def tearDown(self):
        timing.set_mode("measured")

    def test_measured_clock_advances(self):
        timing.set_mode("measured")
        start = timing.clock()
        time.sleep(.002)
        self.assertGreater(timing.clock() - start, .001)

    def test_fixed_clock_is_frozen_but_cpu_is_real(self):
        timing.set_mode("fixed")
        start, cpu_start = timing.clock(), timing.cpu()
        time.sleep(.002)
        self.assertEqual(timing.clock() - start, 0.)
        self.assertGreater(timing.cpu() - cpu_start, .001)

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            timing.set_mode("fast")

    def test_mode_reaches_child_processes(self):
        timing.set_mode("fixed")
        out = subprocess.run([sys.executable, "-c", "from controllers import timing; print(timing.mode())"],
                             capture_output=True, text=True, env=os.environ.copy(), check=True)
        self.assertEqual(out.stdout.strip(), "fixed")


if __name__ == "__main__":
    unittest.main()
