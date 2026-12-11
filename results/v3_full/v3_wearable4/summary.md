# Results: v3_wearable4

## Q1/Q2 patient-specific (mean over runs)

| model             |   event_sensitivity |   fa_per_hour |   latency_median |   latency_mean |   auroc |   auprc |    f1 |   precision |   specificity |
|:------------------|--------------------:|--------------:|-----------------:|---------------:|--------:|--------:|------:|------------:|--------------:|
| cnn               |               1.000 |         1.096 |            7.250 |          7.217 |   0.984 |   0.846 | 0.742 |       0.725 |         0.997 |
| lstm              |               1.000 |         2.754 |            4.200 |          4.367 |   0.974 |   0.691 | 0.541 |       0.436 |         0.990 |
| snn_stream_sparse |               1.000 |         2.345 |            5.500 |          5.867 |   0.960 |   0.711 | 0.619 |       0.575 |         0.991 |


### SNN firing rates over the whole test set

| model             |   layer1_rate |   layer2_rate |
|:------------------|--------------:|--------------:|
| snn_stream_sparse |         0.104 |         0.203 |


### Totals (all patients and seeds)

| model             |   n_seizures |   n_detected |   n_false_alarms |   hours |   fa_per_hour_pooled |   latency_mean_detected |   win_s |
|:------------------|-------------:|-------------:|-----------------:|--------:|---------------------:|------------------------:|--------:|
| cnn               |       13.000 |       13.000 |           44.000 |  46.289 |                0.951 |                   6.231 |   2.000 |
| lstm              |       13.000 |       13.000 |          124.000 |  46.289 |                2.679 |                   4.077 |   2.000 |
| snn_stream_sparse |       13.000 |       13.000 |           90.000 |  46.289 |                1.944 |                   5.385 |   2.000 |


### Per patient

|                                |   event_sensitivity |   fa_per_hour |   latency_median |   auroc |
|:-------------------------------|--------------------:|--------------:|-----------------:|--------:|
| ('chb01', 'cnn')               |               1.000 |         2.613 |            4.000 |   0.995 |
| ('chb01', 'lstm')              |               1.000 |         0.732 |            4.000 |   0.991 |
| ('chb01', 'snn_stream_sparse') |               1.000 |         0.105 |            3.500 |   0.989 |
| ('chb03', 'cnn')               |               1.000 |         0.670 |            2.500 |   0.973 |
| ('chb03', 'lstm')              |               1.000 |         1.340 |            2.500 |   0.970 |
| ('chb03', 'snn_stream_sparse') |               1.000 |         1.340 |            2.500 |   0.972 |
| ('chb05', 'cnn')               |               1.000 |         0.560 |           18.500 |   0.988 |
| ('chb05', 'lstm')              |               1.000 |         7.164 |            3.500 |   0.985 |
| ('chb05', 'snn_stream_sparse') |               1.000 |         5.485 |           11.000 |   0.991 |
| ('chb08', 'cnn')               |               1.000 |         1.636 |            8.750 |   0.976 |
| ('chb08', 'lstm')              |               1.000 |         2.455 |            9.000 |   0.939 |
| ('chb08', 'snn_stream_sparse') |               1.000 |         4.296 |            7.000 |   0.862 |
| ('chb10', 'cnn')               |               1.000 |         0.000 |            2.500 |   0.986 |
| ('chb10', 'lstm')              |               1.000 |         2.080 |            2.000 |   0.984 |
| ('chb10', 'snn_stream_sparse') |               1.000 |         0.502 |            3.500 |   0.986 |


### Paired latency test (seizures detected by both)

| comparison                |   n_seizures_both_detected |   mean_latency_diff_s |   median_latency_diff_s |   faster |   slower |   tied |   wilcoxon_p |   n_unique_seizures |   wilcoxon_p_seed_averaged |
|:--------------------------|---------------------------:|----------------------:|------------------------:|---------:|---------:|-------:|-------------:|--------------------:|---------------------------:|
| snn_stream_sparse vs cnn  |                     13.000 |                -0.846 |                   0.000 |    5.000 |    6.000 |  2.000 |        0.707 |              13.000 |                      0.707 |
| snn_stream_sparse vs lstm |                     13.000 |                 1.308 |                   0.500 |    4.000 |    7.000 |  2.000 |        0.248 |              13.000 |                      0.248 |
