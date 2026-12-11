# Results: v3_cv

## Rotating test seizure (cross-validation) (mean over runs)

| model             |   event_sensitivity |   fa_per_hour |   latency_median |   latency_mean |   auroc |   auprc |    f1 |   precision |   specificity |
|:------------------|--------------------:|--------------:|-----------------:|---------------:|--------:|--------:|------:|------------:|--------------:|
| cnn               |               0.868 |         0.815 |            8.379 |          8.379 |   0.994 |   0.893 | 0.725 |       0.640 |         0.997 |
| snn_stream_sparse |               0.947 |         1.308 |            8.236 |          8.236 |   0.991 |   0.813 | 0.568 |       0.466 |         0.993 |


### SNN firing rates over the whole test set

| model             |   layer1_rate |   layer2_rate |
|:------------------|--------------:|--------------:|
| snn_stream_sparse |         0.097 |         0.215 |


### Totals (all patients and seeds)

| model             |   n_seizures |   n_detected |   n_false_alarms |   hours |   fa_per_hour_pooled |   latency_mean_detected |   win_s |
|:------------------|-------------:|-------------:|-----------------:|--------:|---------------------:|------------------------:|--------:|
| cnn               |       38.000 |       33.000 |          201.000 | 254.811 |                0.789 |                   8.379 |   2.000 |
| snn_stream_sparse |       38.000 |       36.000 |          331.000 | 254.811 |                1.299 |                   8.236 |   2.000 |


### Per patient

|                                |   event_sensitivity |   fa_per_hour |   latency_median |   auroc |
|:-------------------------------|--------------------:|--------------:|-----------------:|--------:|
| ('chb01', 'cnn')               |               0.714 |         0.838 |            3.400 |   0.995 |
| ('chb01', 'snn_stream_sparse') |               0.857 |         1.093 |            3.750 |   0.997 |
| ('chb02', 'cnn')               |               0.667 |         1.447 |            5.000 |   0.997 |
| ('chb02', 'snn_stream_sparse') |               1.000 |         2.755 |            5.833 |   0.995 |
| ('chb03', 'cnn')               |               0.857 |         0.731 |            1.667 |   0.999 |
| ('chb03', 'snn_stream_sparse') |               1.000 |         1.843 |            2.571 |   0.994 |
| ('chb05', 'cnn')               |               1.000 |         0.459 |            3.100 |   0.996 |
| ('chb05', 'snn_stream_sparse') |               1.000 |         0.430 |            5.500 |   0.991 |
| ('chb08', 'cnn')               |               1.000 |         1.621 |            6.600 |   0.982 |
| ('chb08', 'snn_stream_sparse') |               1.000 |         2.076 |           15.100 |   0.968 |
| ('chb10', 'cnn')               |               1.000 |         0.448 |           17.643 |   0.992 |
| ('chb10', 'snn_stream_sparse') |               1.000 |         0.668 |           10.071 |   0.993 |
| ('chb21', 'cnn')               |               0.750 |         0.526 |           22.500 |   0.999 |
| ('chb21', 'snn_stream_sparse') |               0.750 |         0.919 |           21.667 |   0.993 |


### Paired latency test (seizures detected by both)

| comparison               |   n_seizures_both_detected |   mean_latency_diff_s |   median_latency_diff_s |   faster |   slower |   tied |   wilcoxon_p |   n_unique_seizures |   wilcoxon_p_seed_averaged |
|:-------------------------|---------------------------:|----------------------:|------------------------:|---------:|---------:|-------:|-------------:|--------------------:|---------------------------:|
| snn_stream_sparse vs cnn |                     33.000 |                 0.439 |                   1.000 |    7.000 |   21.000 |  5.000 |        0.036 |              33.000 |                      0.036 |
