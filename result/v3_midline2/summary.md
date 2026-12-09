# Results: v3_midline2

## Q1/Q2 patient-specific (mean over runs)

| model             |   event_sensitivity |   fa_per_hour |   latency_median |   latency_mean |   auroc |   auprc |    f1 |   precision |   specificity |
|:------------------|--------------------:|--------------:|-----------------:|---------------:|--------:|--------:|------:|------------:|--------------:|
| cnn               |               0.933 |         3.045 |           11.750 |         11.383 |   0.854 |   0.646 | 0.502 |       0.473 |         0.990 |
| lstm              |               1.000 |        14.154 |           14.300 |         14.167 |   0.926 |   0.429 | 0.331 |       0.248 |         0.921 |
| snn_stream_sparse |               1.000 |        10.467 |           10.900 |         17.167 |   0.959 |   0.576 | 0.423 |       0.368 |         0.941 |


### SNN firing rates over the whole test set

| model             |   layer1_rate |   layer2_rate |
|:------------------|--------------:|--------------:|
| snn_stream_sparse |         0.094 |         0.163 |


### Totals (all patients and seeds)

| model             |   n_seizures |   n_detected |   n_false_alarms |   hours |   fa_per_hour_pooled |   latency_mean_detected |   win_s |
|:------------------|-------------:|-------------:|-----------------:|--------:|---------------------:|------------------------:|--------:|
| cnn               |       13.000 |       12.000 |          164.000 |  46.289 |                3.543 |                  10.417 |   2.000 |
| lstm              |       13.000 |       13.000 |          827.000 |  46.289 |               17.866 |                  13.962 |   2.000 |
| snn_stream_sparse |       13.000 |       13.000 |          645.000 |  46.289 |               13.934 |                  18.692 |   2.000 |


### Per patient

|                                |   event_sensitivity |   fa_per_hour |   latency_median |   auroc |
|:-------------------------------|--------------------:|--------------:|-----------------:|--------:|
| ('chb01', 'cnn')               |               1.000 |         0.105 |            7.000 |   0.995 |
| ('chb01', 'lstm')              |               1.000 |         2.404 |            6.500 |   0.986 |
| ('chb01', 'snn_stream_sparse') |               1.000 |         3.240 |            5.000 |   0.987 |
| ('chb03', 'cnn')               |               1.000 |         1.675 |            6.000 |   0.389 |
| ('chb03', 'lstm')              |               1.000 |        11.726 |            5.000 |   0.929 |
| ('chb03', 'snn_stream_sparse') |               1.000 |         6.701 |            7.500 |   0.947 |
| ('chb05', 'cnn')               |               1.000 |         1.231 |           19.000 |   0.982 |
| ('chb05', 'lstm')              |               1.000 |         2.239 |           19.500 |   0.974 |
| ('chb05', 'snn_stream_sparse') |               1.000 |         3.358 |            9.000 |   0.991 |
| ('chb08', 'cnn')               |               1.000 |         3.682 |            5.500 |   0.953 |
| ('chb08', 'lstm')              |               1.000 |         8.796 |           11.500 |   0.907 |
| ('chb08', 'snn_stream_sparse') |               1.000 |         2.250 |            5.500 |   0.961 |
| ('chb10', 'cnn')               |               0.667 |         8.534 |           21.250 |   0.950 |
| ('chb10', 'lstm')              |               1.000 |        45.608 |           29.000 |   0.834 |
| ('chb10', 'snn_stream_sparse') |               1.000 |        36.787 |           27.500 |   0.911 |


### Paired latency test (seizures detected by both)

| comparison                |   n_seizures_both_detected |   mean_latency_diff_s |   median_latency_diff_s |   faster |   slower |   tied |   wilcoxon_p |   n_unique_seizures |   wilcoxon_p_seed_averaged |
|:--------------------------|---------------------------:|----------------------:|------------------------:|---------:|---------:|-------:|-------------:|--------------------:|---------------------------:|
| snn_stream_sparse vs cnn  |                     12.000 |                 6.917 |                   0.750 |    3.000 |    7.000 |  2.000 |        0.359 |              12.000 |                      0.359 |
| snn_stream_sparse vs lstm |                     13.000 |                 4.731 |                   1.500 |    6.000 |    7.000 |  0.000 |        0.722 |              13.000 |                      0.722 |
