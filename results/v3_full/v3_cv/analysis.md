# Post-hoc analysis: v3_cv

76 saved runs.

## 1. Alarm rule: k consecutive decisions (tau re-chosen on validation per k)

|                          |   sensitivity |   fa_per_hour |   latency_mean |
|:-------------------------|--------------:|--------------:|---------------:|
| (1, 'cnn')               |          0.82 |          1.23 |           5.73 |
| (1, 'snn_stream_sparse') |          0.95 |          3.22 |          12.53 |
| (2, 'cnn')               |          0.84 |          1.09 |           6.12 |
| (2, 'snn_stream_sparse') |          0.92 |          2.19 |          10.47 |
| (3, 'cnn')               |          0.89 |          0.96 |           7.78 |
| (3, 'snn_stream_sparse') |          0.92 |          1.71 |           9.50 |
| (4, 'cnn')               |          0.87 |          0.79 |           8.38 |
| (4, 'snn_stream_sparse') |          0.95 |          1.30 |           8.24 |
| (6, 'cnn')               |          0.84 |          0.54 |           6.08 |
| (6, 'snn_stream_sparse') |          0.95 |          1.02 |           7.51 |
| (8, 'cnn')               |          0.89 |          0.42 |           5.07 |
| (8, 'snn_stream_sparse') |          0.95 |          0.81 |           7.04 |


## 2. Early warnings: output above tau in the 60 s before onset

| model             |   seizures |   with_early_warning |   median_lead_s |   share |   share_by_chance |
|:------------------|-----------:|---------------------:|----------------:|--------:|------------------:|
| cnn               |       38.0 |                  8.0 |             2.0 |     0.2 |               0.0 |
| snn_stream_sparse |       38.0 |                  5.0 |             5.5 |     0.1 |               0.0 |


## 3. Delay vs seizure length (detected seizures)

| model             |     n |   spearman_rho |    p |   missed_median_duration_s |   detected_median_duration_s |
|:------------------|------:|---------------:|-----:|---------------------------:|-----------------------------:|
| cnn               | 33.00 |           0.17 | 0.33 |                      27.00 |                        81.00 |
| snn_stream_sparse | 36.00 |           0.57 | 0.00 |                      31.50 |                        73.00 |


## 4. Fusion of snn_stream_sparse and cnn

| model                              |   seizures |   detected |   sensitivity |   fa_per_hour |   latency_mean |
|:-----------------------------------|-----------:|-----------:|--------------:|--------------:|---------------:|
| cnn                                |      38.00 |      33.00 |          0.87 |          0.79 |           8.38 |
| fusion_max(snn_stream_sparse+cnn)  |      38.00 |      33.00 |          0.87 |          1.33 |           8.48 |
| fusion_mean(snn_stream_sparse+cnn) |      38.00 |      35.00 |          0.92 |          1.18 |           8.24 |
| snn_stream_sparse                  |      38.00 |      36.00 |          0.95 |          1.30 |           8.24 |
