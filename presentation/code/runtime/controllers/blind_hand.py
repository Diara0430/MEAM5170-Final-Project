"""Hand controllers without tactile sensing, for the perception ablation.

The final hand controllers (``SphereCageClosure`` and its subclass ``LeadClosure``) read
per-contact normal forces, contact points and the object centre in ``observe`` (support
detection, thumb load, compliance blending). ``blind(cls)`` returns a subclass whose
``observe`` reads nothing, so those quantities stay at their unloaded values and the fingers
follow the same commanded closure open-loop. The closure trigger (contact onset, or the
predicted arrival for ``LeadClosure``) is unchanged; delay it with ``run_case``'s
``contact_detection_delay``. No learning is used.
"""


def blind(cls):
    def observe(self, model, data, velocity=None):
        self.blind_calls = getattr(self, "blind_calls", 0) + 1

    return type("Blind" + cls.__name__, (cls,), {"observe": observe})
