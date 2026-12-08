# Results: chbmit_lopo_v2



## Q3 cross-patient (LOPO) with adaptation

|                                 |   event_sensitivity |   fa_per_hour |   latency_median |   auroc |
|:--------------------------------|--------------------:|--------------:|-----------------:|--------:|
| ('cnn', 'general')              |               0.911 |         9.088 |           14.300 |   0.935 |
| ('cnn', 'head_finetune')        |               0.933 |         8.166 |           13.133 |   0.951 |
| ('cnn', 'thr_adapt')            |               0.978 |        15.166 |           13.317 |   0.935 |
| ('lstm', 'general')             |               0.822 |        12.861 |           18.500 |   0.919 |
| ('lstm', 'head_finetune')       |               0.978 |        14.640 |           10.867 |   0.920 |
| ('lstm', 'thr_adapt')           |               0.978 |        21.815 |           16.600 |   0.919 |
| ('snn_stream', 'general')       |               0.978 |         7.618 |           14.350 |   0.950 |
| ('snn_stream', 'head_finetune') |               1.000 |        10.419 |           11.100 |   0.950 |
| ('snn_stream', 'thr_adapt')     |               1.000 |        14.795 |           12.800 |   0.950 |
