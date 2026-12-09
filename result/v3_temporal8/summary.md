# Results: v3_temporal8

## Q1/Q2 patient-specific (mean over runs)

| model             |   event_sensitivity |   fa_per_hour |   latency_median |   latency_mean |   auroc |   auprc |    f1 |   precision |   specificity |
|:------------------|--------------------:|--------------:|-----------------:|---------------:|--------:|--------:|------:|------------:|--------------:|
| cnn               |               1.000 |         1.832 |            3.850 |          6.083 |   0.982 |   0.858 | 0.729 |       0.690 |         0.994 |
| lstm              |               1.000 |         3.519 |            5.850 |          7.717 |   0.962 |   0.616 | 0.548 |       0.449 |         0.987 |
| snn_stream_sparse |               1.000 |         1.780 |            9.950 |         10.183 |   0.965 |   0.738 | 0.636 |       0.587 |         0.993 |


### SNN firing rates over the whole test set

| model             |   layer1_rate |   layer2_rate |
|:------------------|--------------:|--------------:|
| snn_stream_sparse |         0.096 |         0.211 |


### Totals (all patients and seeds)

| model             |   n_seizures |   n_detected |   n_false_alarms |   hours |   fa_per_hour_pooled |   latency_mean_detected |   win_s |
|:------------------|-------------:|-------------:|-----------------:|--------:|---------------------:|------------------------:|--------:|
| cnn               |       13.000 |       13.000 |           73.000 |  46.289 |                1.577 |                   6.192 |   2.000 |
| lstm              |       13.000 |       13.000 |          151.000 |  46.289 |                3.262 |                   7.385 |   2.000 |
| snn_stream_sparse |       13.000 |       13.000 |           62.000 |  46.289 |                1.339 |                   8.577 |   2.000 |


### Per patient

|                                |   event_sensitivity |   fa_per_hour |   latency_median |   auroc |
|:-------------------------------|--------------------:|--------------:|-----------------:|--------:|
| ('chb01', 'cnn')               |               1.000 |         0.209 |            4.000 |   0.996 |
| ('chb01', 'lstm')              |               1.000 |         2.509 |            4.500 |   0.995 |
| ('chb01', 'snn_stream_sparse') |               1.000 |         0.418 |            3.500 |   0.984 |
| ('chb03', 'cnn')               |               1.000 |         5.919 |            1.500 |   0.972 |
| ('chb03', 'lstm')              |               1.000 |        11.614 |            2.500 |   0.969 |
| ('chb03', 'snn_stream_sparse') |               1.000 |         2.457 |            2.500 |   0.967 |
| ('chb05', 'cnn')               |               1.000 |         0.784 |            7.750 |   0.991 |
| ('chb05', 'lstm')              |               1.000 |         1.007 |            6.500 |   0.982 |
| ('chb05', 'snn_stream_sparse') |               1.000 |         1.455 |           11.250 |   0.995 |
| ('chb08', 'cnn')               |               1.000 |         2.250 |            3.000 |   0.967 |
| ('chb08', 'lstm')              |               1.000 |         2.250 |           13.250 |   0.891 |
| ('chb08', 'snn_stream_sparse') |               1.000 |         4.500 |           30.000 |   0.897 |
| ('chb10', 'cnn')               |               1.000 |         0.000 |            3.000 |   0.982 |
| ('chb10', 'lstm')              |               1.000 |         0.215 |            2.500 |   0.972 |
| ('chb10', 'snn_stream_sparse') |               1.000 |         0.072 |            2.500 |   0.984 |


### Paired latency test (seizures detected by both)

| comparison                |   n_seizures_both_detected |   mean_latency_diff_s |   median_latency_diff_s |   faster |   slower |   tied |   wilcoxon_p |   n_unique_seizures |   wilcoxon_p_seed_averaged |
|:--------------------------|---------------------------:|----------------------:|------------------------:|---------:|---------:|-------:|-------------:|--------------------:|---------------------------:|
| snn_stream_sparse vs cnn  |                     13.000 |                 2.385 |                   0.000 |    5.000 |    5.000 |  3.000 |        0.787 |              13.000 |                      0.787 |
| snn_stream_sparse vs lstm |                     13.000 |                 1.192 |                   0.000 |    5.000 |    3.000 |  5.000 |        0.945 |              13.000 |                      0.945 |
