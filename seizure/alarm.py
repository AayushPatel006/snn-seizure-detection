"""Step 6: the alarm rule shared by every model.

An alarm fires at the first decision where the last `k` consecutive window
probabilities are all >= tau. After an alarm, no new alarm can fire for
`refractory_s` seconds (one seizure should not produce a burst of alarms).
The alarm time is the end time of the k-th window, i.e. the moment a real
monitor could have raised it.
"""
from __future__ import annotations

import numpy as np


def alarm_times(t: np.ndarray, p: np.ndarray, tau: float, k: int, refractory_s: float = 60.0) -> np.ndarray:
    above = p >= tau
    alarms, run, last = [], 0, -np.inf
    for ti, a in zip(t, above):
        run = run + 1 if a else 0
        if run >= k and ti - last >= refractory_s:
            alarms.append(ti)
            last = ti
            run = 0
    return np.asarray(alarms, dtype=float)
