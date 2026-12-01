"""Finger closure that starts before the predicted contact, so the cage is closing at impact.

The nominal hand (``SphereCageClosure``) starts its 140 ms closure only once the object
touches the hand. With a soft hand the object stays embedded long enough; with stiffer
contact it bounces or slides out first (``results/finger_model``). Human catchers start
closing a fixed time before impact and reach peak closing speed at contact
(Cesqui et al., PMC4938428), and Rollin' Justin requires the fingers to close before the ball
can bounce out (Baeuml et al., ICRA 2010 workshop).

``lead`` starts the same closure ``lead`` seconds before the planner's predicted arrival
``nominal``; afterwards the closure clock simply keeps running (it is not restarted at
contact), so contact before or after the prediction continues the same motion.
``closure_duration`` optionally shortens the 140 ms unloaded closure.

``arrival_error`` (s) shifts the arrival time the hand acts on (positive: the hand believes the
object arrives later than the planner predicts, so it closes later); ``arrival_jitter`` adds a
per-throw Gaussian error with that standard deviation, drawn from ``jitter_seed``. Both exist only
to test how sensitive the lead is to arrival-time errors. ``DEFAULT_LEAD`` (115 ms) is the lead
selected on development seeds and confirmed on held-out seeds (``results/cushion``). No learning
is used.
"""
from dataclasses import replace

import numpy as np

from controllers.sphere_cage import SphereCageClosure


DEFAULT_LEAD = .115


class LeadClosure(SphereCageClosure):
    def __init__(self, model, hand, *, lead=DEFAULT_LEAD, closure_duration=None, arrival_error=0.,
                 arrival_jitter=0., jitter_seed=None, **kwargs):
        super().__init__(model, hand, **kwargs)
        if not 0 <= lead <= .2:
            raise ValueError("lead must be within [0, 0.2] s")
        if closure_duration is not None:
            if not .03 <= closure_duration <= .3:
                raise ValueError("closure_duration must be within [0.03, 0.3] s")
            self.config = replace(self.config, unloaded_duration=closure_duration)
        if arrival_jitter < 0 or abs(arrival_error) > .1:
            raise ValueError("arrival_jitter must be >= 0 and |arrival_error| <= 0.1 s")
        self.lead = lead
        self.arrival_offset = float(arrival_error)
        if arrival_jitter > 0:
            self.arrival_offset += float(np.random.default_rng(jitter_seed).normal(0., arrival_jitter))
        self.early = None            # time the closure clock started
        self.early_steps = 0

    def prepare(self, model, data, now, nominal):
        if self.lead > 0 and nominal is not None and now >= nominal + self.arrival_offset - self.lead - 1e-10:
            if self.early is None:
                self.early = now
            self.early_steps += 1
            super().command(model, data, now - self.early)
            return
        super().prepare(model, data, now, nominal)

    def command(self, model, data, elapsed):
        if self.early is not None:
            elapsed = float(data.time) - self.early
        super().command(model, data, elapsed)

    def diagnostics(self):
        return dict(lead_steps=self.early_steps, lead_s=self.lead, arrival_offset_s=self.arrival_offset,
                    closure_duration_s=self.config.unloaded_duration)
