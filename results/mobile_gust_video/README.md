# Mobile-base gust catch replay

This is a newly rendered, fixed-timing reproduction of the third throw in the continuous
three-throw simulation in `runs/mobile_deadline_guard/confirmation/874208_gust_baseline.json`.
Configuration: `gust`, wind-aware estimator/fallback, predictive contact, 20 ms delayed contact
signal, blind hand, base request; deadline-guard off. The chosen throw is held and qualified
under the continuous mobile scoring; peak arm acceleration is 3.973 rad/s², peak speed 0.719
rad/s and maximum cart displacement relative to its launch position 0.415 m. Its full scoring
uses the simulation run, not just the displayed clip. It is not a 2-second hold demonstration.

The gust acceleration pulse is applied by the simulated environment from 0.269 to 0.466 seconds
after launch; first hand contact is at 1.022 seconds after launch. The controller observes noisy,
delayed measurements, not the true gust. The overlay's orange and blue curves show simulated
ball and cart positions in the world frame, not a predicted trajectory. The clip covers the third
throw only, at 0.6x playback; the first two throws were simulated to preserve the continuous
robot state. Replay held, qualified, first-contact time, close time, cart displacement and overall
three-throw score matched the archived fixed-timing result exactly. The source record remains the
basis for the result; this replay and selected example do not imply a general success rate.

The entire 12-seed gust baseline cohort has 8 held and 2 qualified outcomes among 36 scheduled
slots, including six slots not launched, under this same combined policy. Source:
`results/mobile_deadline_guard/confirmation_v2/summary.csv`.
