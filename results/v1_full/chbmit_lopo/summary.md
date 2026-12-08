# Results: chbmit_lopo



## Q3 cross-patient (LOPO) with adaptation

|                           |   event_sensitivity |   fa_per_hour |   latency_median |   auroc |
|:--------------------------|--------------------:|--------------:|-----------------:|--------:|
| ('cnn', 'general')        |               0.667 |        14.673 |            6.500 |   0.917 |
| ('cnn', 'head_finetune')  |               0.889 |         1.265 |           13.583 |   0.943 |
| ('cnn', 'thr_adapt')      |               0.667 |        13.112 |           15.000 |   0.917 |
| ('lstm', 'general')       |               0.667 |        12.660 |           22.375 |   0.909 |
| ('lstm', 'head_finetune') |               0.333 |         0.273 |           13.250 |   0.908 |
| ('lstm', 'thr_adapt')     |               0.667 |         5.347 |            8.875 |   0.909 |
| ('snn', 'general')        |               0.444 |         0.341 |           17.875 |   0.896 |
| ('snn', 'head_finetune')  |               0.667 |         0.502 |           14.375 |   0.904 |
| ('snn', 'thr_adapt')      |               0.667 |         0.639 |           14.375 |   0.896 |
