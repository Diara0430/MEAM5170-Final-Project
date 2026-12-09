import unittest
from unittest.mock import patch

from meam517_catching import config, parser_for


class DemoTimingTest(unittest.TestCase):
    def test_opt_in_flags_default_off(self):
        with patch.dict('os.environ', {}, clear=True):
            for command in ('fixed', 'shape', 'mobile'):
                with self.subTest(command=command):
                    args=parser_for(config()).parse_args([command])
                    self.assertEqual(args.timing, 'measured')
                    self.assertFalse(args.fast_demo)
                    self.assertFalse(args.profile_times)

    def test_flags_are_available_for_both_demos(self):
        for command in ('fixed', 'shape'):
            with self.subTest(command=command):
                args=parser_for(config()).parse_args([command,'--timing','fixed','--fast-demo','--profile-times'])
                self.assertEqual(args.timing,'fixed')
                self.assertTrue(args.fast_demo)
                self.assertTrue(args.profile_times)


if __name__=='__main__':
    unittest.main()
