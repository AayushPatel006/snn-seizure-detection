# Results: v3_right8

## Q1/Q2 patient-specific (mean over runs)

| model             |   event_sensitivity |   fa_per_hour |   latency_median |   latency_mean |   auroc |   auprc |    f1 |   precision |   specificity |
|:------------------|--------------------:|--------------:|-----------------:|---------------:|--------:|--------:|------:|------------:|--------------:|
| cnn               |               1.000 |         0.777 |            4.900 |          4.933 |   0.891 |   0.732 | 0.680 |       0.785 |         0.998 |
| lstm              |               1.000 |         3.140 |            5.650 |          8.650 |   0.954 |   0.508 | 0.437 |       0.434 |         0.985 |
| snn_stream_sparse |               1.000 |         1.416 |            7.400 |          7.300 |   0.955 |   0.753 | 0.642 |       0.640 |         0.996 |


### SNN firing rates over the whole test set

| model             |   layer1_rate |   layer2_rate |
|:------------------|--------------:|--------------:|
| snn_stream_sparse |         0.096 |         0.189 |


### Totals (all patients and seeds)

| model             |   n_seizures |   n_detected |   n_false_alarms |   hours |   fa_per_hour_pooled |   latency_mean_detected |   win_s |
|:------------------|-------------:|-------------:|-----------------:|--------:|---------------------:|------------------------:|--------:|
| cnn               |       13.000 |       13.000 |           28.000 |  46.289 |                0.605 |                   4.577 |   2.000 |
| lstm              |       13.000 |       13.000 |          184.000 |  46.289 |                3.975 |                   8.923 |   2.000 |
| snn_stream_sparse |       13.000 |       13.000 |           57.000 |  46.289 |                1.231 |                   7.769 |   2.000 |


### Per patient

|                                |   event_sensitivity |   fa_per_hour |   latency_median |   auroc |
|:-------------------------------|--------------------:|--------------:|-----------------:|--------:|
| ('chb01', 'cnn')               |               1.000 |         0.000 |            3.500 |   0.992 |
| ('chb01', 'lstm')              |               1.000 |         1.359 |            4.000 |   0.979 |
| ('chb01', 'snn_stream_sparse') |               1.000 |         0.836 |            3.500 |   0.981 |
| ('chb03', 'cnn')               |               1.000 |         0.112 |            2.500 |   0.512 |
| ('chb03', 'lstm')              |               1.000 |         0.000 |            3.000 |   0.945 |
| ('chb03', 'snn_stream_sparse') |               1.000 |         0.223 |            2.500 |   0.867 |
| ('chb05', 'cnn')               |               1.000 |         0.672 |            1.250 |   0.999 |
| ('chb05', 'lstm')              |               1.000 |         1.343 |            3.750 |   0.970 |
| ('chb05', 'snn_stream_sparse') |               1.000 |         1.455 |            1.500 |   0.999 |
| ('chb08', 'cnn')               |               1.000 |         2.455 |           13.250 |   0.968 |
| ('chb08', 'lstm')              |               1.000 |         2.455 |           10.000 |   0.927 |
| ('chb08', 'snn_stream_sparse') |               1.000 |         3.273 |            7.000 |   0.953 |
| ('chb10', 'cnn')               |               1.000 |         0.645 |            4.000 |   0.984 |
| ('chb10', 'lstm')              |               1.000 |        10.541 |            7.500 |   0.947 |
| ('chb10', 'snn_stream_sparse') |               1.000 |         1.291 |           22.500 |   0.976 |


### Paired latency test (seizures detected by both)

| comparison                |   n_seizures_both_detected |   mean_latency_diff_s |   median_latency_diff_s |   faster |   slower |   tied |   wilcoxon_p |   n_unique_seizures |   wilcoxon_p_seed_averaged |
|:--------------------------|---------------------------:|----------------------:|------------------------:|---------:|---------:|-------:|-------------:|--------------------:|---------------------------:|
| snn_stream_sparse vs cnn  |                     13.000 |                 3.192 |                   0.000 |    3.000 |    6.000 |  4.000 |        0.430 |              13.000 |                      0.430 |
| snn_stream_sparse vs lstm |                     13.000 |                -1.154 |                  -1.000 |    8.000 |    3.000 |  2.000 |        0.181 |              13.000 |                      0.181 |
