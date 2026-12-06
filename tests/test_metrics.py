import numpy as np
import torch

from seizure.alarm import alarm_times
from seizure.encoding import delta_modulate
from seizure.metrics import event_metrics, score_recording


def test_alarm_k_consecutive_and_refractory():
    t = np.arange(0, 20, 0.5)
    p = np.zeros_like(t)
    p[10:16] = 0.9          # t = 5.0 .. 7.5
    p[30:34] = 0.9          # t = 15.0 .. 16.5
    a = alarm_times(t, p, tau=0.5, k=3, refractory_s=5)
    assert np.allclose(a, [6.0, 16.0])
    a = alarm_times(t, p, tau=0.5, k=3, refractory_s=60)
    assert np.allclose(a, [6.0])


def test_score_recording_latency_and_fa():
    s = score_recording(np.array([100.0, 1000.0, 1250.0]), [(990.0, 1040.0)], 3600, post_tol_s=30)
    assert s["detected"] == [True]
    assert s["latencies"] == [10.0]
    assert s["n_fa"] == 2


def test_late_alarm_is_neither_detection_nor_false_alarm():
    s = score_recording(np.array([1050.0]), [(990.0, 1040.0)], 3600, post_tol_s=30)
    assert s["detected"] == [False] and s["n_fa"] == 0


def test_event_metrics_end_to_end():
    t = np.arange(2, 600, 0.5)
    p = ((t >= 305) & (t <= 330)).astype(float)
    m = event_metrics([dict(t=t, p=p, seizures=[(300.0, 340.0)], duration=600.0, name="r")], 0.5, 4)
    assert m["event_sensitivity"] == 1.0 and m["n_false_alarms"] == 0
    assert abs(m["latency_median"] - 6.5) < 1e-9   # first above-threshold at 305, 4th consecutive at 306.5


def test_delta_modulation_counts():
    x = torch.linspace(0, 3, 31).view(1, 1, -1)     # ramp rising 0.1 per step
    s = delta_modulate(x, thr=0.3)
    assert s.shape == (1, 2, 31)
    assert int(s[0, 0].sum()) == 10 and int(s[0, 1].sum()) == 0


def test_parse_chbmit_summary(tmp_path):
    from seizure.data.chbmit import parse_summary
    f = tmp_path / "s.txt"
    f.write_text("File Name: chb01_03.edf\nNumber of Seizures in File: 1\nSeizure Start Time: 2996 seconds\n"
                 "Seizure End Time: 3036 seconds\n\nFile Name: chb01_04.edf\nNumber of Seizures in File: 0\n\n"
                 "File Name: chb04_08.edf\nNumber of Seizures in File: 2\nSeizure 1 Start Time: 6446 seconds\n"
                 "Seizure 1 End Time: 6557 seconds\nSeizure 2 Start Time: 7804 seconds\nSeizure 2 End Time: 7853 seconds\n")
    s = parse_summary(f)
    assert s["chb01_03.edf"] == [(2996.0, 3036.0)] and s["chb01_04.edf"] == []
    assert s["chb04_08.edf"] == [(6446.0, 6557.0), (7804.0, 7853.0)]
