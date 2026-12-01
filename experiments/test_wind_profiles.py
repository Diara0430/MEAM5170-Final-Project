import unittest

import numpy as np

from experiments.wind_profiles import (PROFILES, FrozenObserver, WindForce, equivalent_wind_speed,
                                       mcnemar_exact, paired_comparison, wilson, wind_for)

G = np.array([0., 0., -9.81])


class WindProfileTest(unittest.TestCase):
    def test_wind_is_reproducible_horizontal_and_sized_by_shift(self):
        for profile in PROFILES:
            a, b = wind_for(profile, 950, 3, 1.), wind_for(profile, 950, 3, 1.)
            np.testing.assert_array_equal(a.acceleration, b.acceleration)
            self.assertEqual((a.onset, a.length), (b.onset, b.length))
            self.assertEqual(a.acceleration[2], 0.)
        self.assertFalse(np.any(wind_for("calm", 950, 3, 1.).at(.4)))
        for seed in range(20):
            for duration in (.9, 1.15):
                for profile, (low, high) in (("steady", (.05, .15)), ("gust", (.05, .15)),
                                             ("strong", (.25, .40))):
                    wind = wind_for(profile, seed, 1, duration)
                    shift = np.linalg.norm(wind.displacement(duration))
                    self.assertTrue(low - 1e-9 <= shift <= high + 1e-9, (profile, shift))
        steady = wind_for("steady", 950, 3, 1.)
        self.assertTrue(np.allclose(steady.at(.0), steady.at(1.5)))
        gust = wind_for("gust", 950, 3, 1.)
        self.assertFalse(np.any(gust.at(gust.onset - 1e-3)))
        self.assertTrue(np.any(gust.at(gust.onset + 1e-3)))
        self.assertFalse(np.any(gust.at(gust.onset + gust.length + 1e-3)))

    def test_equivalent_wind_speed_is_physical(self):
        # 0.2 m/s^2 on the 60 g, 50 mm ball corresponds to roughly a 4.7 m/s cross-wind.
        self.assertAlmostEqual(equivalent_wind_speed(np.array([.2, 0., 0.])), 4.65, places=1)
        speeds = [equivalent_wind_speed(wind_for("steady", s, 0, 1.).acceleration) for s in range(20)]
        self.assertTrue(2. < min(speeds) and max(speeds) < 8.)

    def test_displacement_matches_numerical_integration(self):
        wind = wind_for("gust", 951, 5, 1.)
        dt, p, v = 1e-4, np.zeros(3), np.zeros(3)
        for k in range(int(1. / dt)):
            v = v + dt * wind.at(k * dt)
            p = p + dt * v
        np.testing.assert_allclose(p, wind.displacement(1.), atol=2e-3 * np.linalg.norm(p) + 1e-6)

    def test_wind_force_sets_only_projectile_force(self):
        class Body:
            id, mass = 2, np.array([.06])

        class Model:
            def body(self, name):
                assert name == "projectile"
                return Body()

        class Data:
            time = .1
            xfrc_applied = np.zeros((4, 6))

        seen = []
        hook = WindForce(wind_for("steady", 950, 0, 1.), inner=lambda m, d, i: seen.append(i))
        data = Data()
        hook(Model(), data, {"first_contact_s": None})
        np.testing.assert_allclose(data.xfrc_applied[2, :3], .06 * wind_for("steady", 950, 0, 1.).at(.1))
        self.assertFalse(np.any(np.delete(data.xfrc_applied, 2, axis=0)))
        self.assertEqual(len(seen), 1)


class FrozenObserverTest(unittest.TestCase):
    def test_keeps_first_estimate(self):
        sensor = FrozenObserver(G, 3)
        first = None
        for k in range(20):
            t = .02 * k
            estimate = sensor.sample(t, np.array([t, 0., 1.]) + .5 * G * t * t)
            if estimate is not None and first is None:
                first = estimate
        self.assertIsNotNone(first)
        self.assertIs(sensor.estimate, first)
        self.assertAlmostEqual(first.time, .16)


class PairedStatisticsTest(unittest.TestCase):
    def test_mcnemar_and_wilson(self):
        self.assertAlmostEqual(mcnemar_exact(0, 6), 2 / 64)
        self.assertEqual(mcnemar_exact(0, 0), 1.)
        self.assertAlmostEqual(mcnemar_exact(3, 3), 1.)
        low, high = wilson(8, 10)
        self.assertAlmostEqual(low, .4902, places=3)
        self.assertAlmostEqual(high, .9433, places=3)

    def test_paired_comparison_counts_discordant_throws(self):
        rows = [dict(seed=1, case=c, observer=o, held=h, qualified=h)
                for c, (ka, kb) in enumerate([(1, 1), (1, 0), (1, 0), (0, 1), (0, 0)])
                for o, h in (("kf", ka), ("ls", kb))]
        r = paired_comparison(rows, ("seed", "case"), "kf", "ls")
        self.assertEqual((r["pairs"], r["only_a"], r["only_b"], r["a_success"], r["b_success"]), (5, 2, 1, 3, 2))


if __name__ == "__main__":
    unittest.main()
