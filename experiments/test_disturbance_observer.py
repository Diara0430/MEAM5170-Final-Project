import unittest

import numpy as np

from controllers.ball_observer import BallObserver
from controllers.disturbance_observer import DisturbanceObserver, WindGatedObserver

G = np.array([0., 0., -9.81])
P0, V0 = np.array([.5, -.1, .8]), np.array([-1.3, .3, 3.0])


def truth(t, onset, length, acc):
    """Ballistic flight plus a constant world acceleration on [onset, onset+length)."""
    def pos_vel(t):
        pos, vel = P0 + V0 * t + .5 * G * t * t, V0 + G * t
        s = np.clip(t - onset, 0., length)
        e = max(t - onset - length, 0.)
        return pos + acc * (.5 * s * s + s * e), vel + acc * s
    return pos_vel(t)


def run(observer, onset, length, acc, t_end=.2, dt=.02):
    out = []
    for frame in range(int(round(t_end / dt)) + 1):
        t = frame * dt
        est = observer.sample(t, truth(t, onset, length, acc)[0])
        out.append((t, est))
    return out


def error_at(est, t_pred, onset, length, acc):
    p, _ = est.at(t_pred)
    return np.linalg.norm(p - truth(t_pred, onset, length, acc)[0])


class DisturbanceObserverTest(unittest.TestCase):
    def test_noise_free_ballistic_flight_is_exact(self):
        obs = DisturbanceObserver(G, 1, noise_m=1e-9)
        est = run(obs, 9., 0., np.zeros(3))[-1][1]
        p, v = est.at(.2)
        np.testing.assert_allclose(p, truth(.2, 9., 0., np.zeros(3))[0], atol=1e-6)
        np.testing.assert_allclose(est.disturbance, 0., atol=1e-4)
        self.assertEqual(obs.gust_count, 0)

    def test_clean_flight_rarely_raises_false_alarms(self):
        alarms = 0
        for seed in range(40):
            obs = DisturbanceObserver(G, seed)
            run(obs, 9., 0., np.zeros(3), t_end=.4)
            alarms += obs.gust_count > 0
        self.assertLessEqual(alarms, 4)          # <= 10 % of 40 clean launches

    def compare(self, acc, onset, length, t_end, t_pred, n=40):
        kf_err, ls_err, delays = [], [], []
        for seed in range(n):
            kf = DisturbanceObserver(G, seed)
            ls = BallObserver(G, seed, min_frames=8, window=16)
            last_kf = run(kf, onset, length, acc, t_end=t_end)[-1][1]
            last_ls = run(ls, onset, length, acc, t_end=t_end)[-1][1]
            kf_err.append(error_at(last_kf, t_pred, onset, length, acc))
            ls_err.append(error_at(last_ls, t_pred, onset, length, acc))
            if kf.first_detection_time is not None:
                delays.append(kf.first_detection_time - onset)
        return np.mean(kf_err), np.mean(ls_err), delays

    def test_sustained_gust_prediction_beats_gravity_only_fit(self):
        kf, ls, delays = self.compare(np.array([0., 3., 0.]), .10, .25, .30, .50)
        print(f"\nsustained 3 m/s^2 gust, error at +200 ms: KF {1000*kf:.0f} mm, "
              f"LS {1000*ls:.0f} mm, flagged {len(delays)}/40")
        self.assertLess(kf, .5 * ls)

    def test_short_pulse_is_not_worse_than_gravity_only_fit(self):
        # Scene-like pulse (3 m/s^2 for 80 ms). With a 2 mm, 50 Hz position-only sensor this is
        # barely observable; the requirement is only that the filter does not make it worse.
        kf, ls, delays = self.compare(np.array([0., 3., 0.]), .10, .08, .26, .35)
        print(f"\n80 ms pulse, error at 0.35 s: KF {1000*kf:.1f} mm, LS {1000*ls:.1f} mm, "
              f"flagged {len(delays)}/40")
        self.assertLessEqual(kf, ls)

    def test_very_strong_gust_is_flagged(self):
        _, _, delays = self.compare(np.array([0., 12., 0.]), .10, .25, .30, .50, n=20)
        self.assertGreaterEqual(len(delays), 18)

    def test_eight_frame_start_matches_ball_observer(self):
        kf, ls = DisturbanceObserver(G, 5, min_frames=8), BallObserver(G, 5)
        first = {}
        for frame in range(12):
            t = .02 * frame
            for name, obs in (("kf", kf), ("ls", ls)):
                if obs.sample(t, truth(t, 9., 0., np.zeros(3))[0]) is not None:
                    first.setdefault(name, t)
        self.assertAlmostEqual(first["kf"], first["ls"])
        self.assertEqual(len(kf.frames), 11)

    def test_upward_acceleration_estimate_has_no_descending_crossing(self):
        est = run(DisturbanceObserver(G, 2), 9., 0., np.zeros(3))[-1][1]
        lifted = type(est)(est.time, est.position, est.velocity, np.array([0., 0., .5]))
        self.assertIsNone(lifted.descending_crossing(0.))

    def test_covariance_is_positive_definite_and_timestamps_must_increase(self):
        obs = DisturbanceObserver(G, 3)
        est = run(obs, .1, .05, np.array([2., 0., 0.]))[-1][1]
        self.assertGreater(np.linalg.eigvalsh(est.covariance).min(), 0.)
        self.assertGreater(est.position_std_at(.4), est.position_std_at(.2))
        with self.assertRaises(ValueError):
            obs.sample(.1, np.zeros(3))


class WindGatedObserverTest(unittest.TestCase):
    """1 s flight, 50 Hz, 2 mm noise; forecast made 200 ms before the catch time."""

    @staticmethod
    def forecast_errors(acc, onset, length, seeds=range(40)):
        gated, ls = [], []
        for seed in seeds:
            for observer, out in ((WindGatedObserver(G, seed), gated), (BallObserver(G, seed), ls)):
                last = run(observer, onset, length, acc, t_end=.8)[-1][1]
                out.append(error_at(last, 1., onset, length, acc))
        return np.mean(gated), np.mean(ls)

    def test_calm_flight_reproduces_ball_observer_exactly(self):
        gated, ls = WindGatedObserver(G, 4), BallObserver(G, 4)
        for frame in range(41):
            t = .02 * frame
            position = truth(t, 9., 0., np.zeros(3))[0]
            a, b = gated.sample(t, position), ls.sample(t, position)
            self.assertEqual(a is None, b is None)
            if a is not None and not a.gust_detected:
                np.testing.assert_allclose(a.position, b.position, atol=1e-12)
                np.testing.assert_allclose(a.velocity, b.velocity, atol=1e-12)
                np.testing.assert_array_equal(a.gravity, b.gravity)

    def test_steady_wind_forecast_is_better(self):
        gated, ls = self.forecast_errors(np.array([.2, .1, 0.]), 0., 9.)
        print(f"\nsteady 0.22 m/s^2, forecast 200 ms ahead: gated {1000*gated:.1f} mm, LS {1000*ls:.1f} mm")
        self.assertLess(gated, .6 * ls)

    def test_ended_gust_is_not_extrapolated(self):
        gated, ls = self.forecast_errors(np.array([0., 1., 0.]), .3, .2)
        print(f"\ngust ended 0.3 s before forecast: gated {1000*gated:.1f} mm, LS {1000*ls:.1f} mm")
        self.assertLess(gated, 1.2 * ls + .002)


if __name__ == "__main__":
    unittest.main()
