"""Decision clock for controller deadlines.

Controllers compare elapsed time against their budgets (20 ms planning period, 2 ms
command step) and drop or cut short work that is late. With the real clock, which work
is late depends on the machine and on its load at that moment, so the same throw can
end differently on two runs, and a slower method can look worse only because it is
slower in Python. That happened twice in this project (see results/wind_catch and
results/irregular_catch).

``measured`` (default): ``clock()`` is ``time.perf_counter()``; behaviour is unchanged.
``fixed``: ``clock()`` does not advance, so every computation counts as instantaneous and
no deadline is ever missed. The modelled latency (a plan takes effect one period after
its measurement) is unchanged, so this is "a computer fast enough for the budget".
Use it for paired comparisons, and report the measured CPU time separately.

Select with ``set_mode`` or the environment variable ``MEAM_TIMING=fixed``.
"""
import os
import time

MODES = ("measured", "fixed")
_mode = os.environ.get("MEAM_TIMING", "measured")
if _mode not in MODES:
    raise ValueError(f"MEAM_TIMING must be one of {MODES}")


def set_mode(mode):
    global _mode
    if mode not in MODES:
        raise ValueError(f"Timing mode must be one of {MODES}")
    _mode = mode
    os.environ["MEAM_TIMING"] = mode      # inherited by worker processes


def mode():
    return _mode


def clock():
    """Time used for deadline decisions (frozen in fixed mode)."""
    return 0. if _mode == "fixed" else time.perf_counter()


def cpu():
    """Real elapsed time, for reporting only; never use it for control decisions."""
    return time.perf_counter()
