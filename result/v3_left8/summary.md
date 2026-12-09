# Results: v3_left8

## Q1/Q2 patient-specific (mean over runs)

| model             |   event_sensitivity |   fa_per_hour |   latency_median |   latency_mean |   auroc |   auprc |    f1 |   precision |   specificity |
|:------------------|--------------------:|--------------:|-----------------:|---------------:|--------:|--------:|------:|------------:|--------------:|
| cnn               |               1.000 |         3.079 |            8.600 |         10.133 |   0.977 |   0.808 | 0.702 |       0.641 |         0.990 |
| lstm              |               1.000 |         3.638 |           11.250 |         16.417 |   0.957 |   0.642 | 0.566 |       0.455 |         0.987 |
| snn_stream_sparse |               1.000 |         2.291 |            8.950 |          8.983 |   0.955 |   0.716 | 0.656 |       0.590 |         0.986 |


### SNN firing rates over the whole test set

| model             |   layer1_rate |   layer2_rate |
|:------------------|--------------:|--------------:|
| snn_stream_sparse |         0.099 |         0.211 |


### Totals (all patients and seeds)

| model             |   n_seizures |   n_detected |   n_false_alarms |   hours |   fa_per_hour_pooled |   latency_mean_detected |   win_s |
|:------------------|-------------:|-------------:|-----------------:|--------:|---------------------:|------------------------:|--------:|
| cnn               |       13.000 |       13.000 |           93.000 |  46.289 |                2.009 |                   9.269 |   2.000 |
| lstm              |       13.000 |       13.000 |          127.000 |  46.289 |                2.744 |                  16.346 |   2.000 |
| snn_stream_sparse |       13.000 |       13.000 |           70.000 |  46.289 |                1.512 |                   7.769 |   2.000 |


### Per patient

|                                |   event_sensitivity |   fa_per_hour |   latency_median |   auroc |
|:-------------------------------|--------------------:|--------------:|-----------------:|--------:|
| ('chb01', 'cnn')               |               1.000 |         0.209 |            6.500 |   0.996 |
| ('chb01', 'lstm')              |               1.000 |         5.017 |           17.500 |   0.978 |
| ('chb01', 'snn_stream_sparse') |               1.000 |         1.568 |            5.500 |   0.995 |
| ('chb03', 'cnn')               |               1.000 |         1.228 |            2.000 |   0.986 |
| ('chb03', 'lstm')              |               1.000 |         0.223 |            2.500 |   0.981 |
| ('chb03', 'snn_stream_sparse') |               1.000 |         0.112 |            2.500 |   0.951 |
| ('chb05', 'cnn')               |               1.000 |         2.910 |           25.500 |   0.976 |
| ('chb05', 'lstm')              |               1.000 |         0.336 |           24.500 |   0.961 |
| ('chb05', 'snn_stream_sparse') |               1.000 |         0.895 |           26.500 |   0.981 |
| ('chb08', 'cnn')               |               1.000 |        11.046 |            6.000 |   0.936 |
| ('chb08', 'lstm')              |               1.000 |        11.251 |            9.250 |   0.891 |
| ('chb08', 'snn_stream_sparse') |               1.000 |         8.591 |            7.250 |   0.886 |
| ('chb10', 'cnn')               |               1.000 |         0.000 |            3.000 |   0.989 |
| ('chb10', 'lstm')              |               1.000 |         1.362 |            2.500 |   0.973 |
| ('chb10', 'snn_stream_sparse') |               1.000 |         0.287 |            3.000 |   0.963 |


### Paired latency test (seizures detected by both)

| comparison                |   n_seizures_both_detected |   mean_latency_diff_s |   median_latency_diff_s |   faster |   slower |   tied |   wilcoxon_p |   n_unique_seizures |   wilcoxon_p_seed_averaged |
|:--------------------------|---------------------------:|----------------------:|------------------------:|---------:|---------:|-------:|-------------:|--------------------:|---------------------------:|
| snn_stream_sparse vs cnn  |                     13.000 |                -1.500 |                   0.500 |    5.000 |    7.000 |  1.000 |        0.749 |              13.000 |                      0.749 |
| snn_stream_sparse vs lstm |                     13.000 |                -8.577 |                   0.000 |    4.000 |    4.000 |  5.000 |        0.312 |              13.000 |                      0.312 |
