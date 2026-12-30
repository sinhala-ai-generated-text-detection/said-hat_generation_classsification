# Generalisation — leave-one-generator-out and training-size control

Normalized Sinhala-HAT, single seed (42), each model's in-distribution LR.

## Leave-one-generator-out

`indist_same_slice` is the model's in-distribution 3-seed score on the held-out generator's slice of the test split. `real` marks a drop larger than twice the larger of that slice's seed spread and the model's overall seed std.

| Model         | held_out_generator   |    lr |   holdout_f1 |   indist_same_slice |    drop |   threshold | real   |
|:--------------|:---------------------|------:|-------------:|--------------------:|--------:|------------:|:-------|
| LaBSE         | deepseek-v3          | 5e-05 |       0.8025 |              0.8413 |  0.0388 |      0.0147 | yes    |
| LaBSE         | gemini-2.5-pro       | 5e-05 |       0.8466 |              0.8707 |  0.024  |      0.021  | yes    |
| LaBSE         | gpt-4o               | 5e-05 |       0.8118 |              0.8808 |  0.069  |      0.0032 | yes    |
| SinBERT-large | deepseek-v3          | 2e-05 |       0.7919 |              0.7966 |  0.0047 |      0.0248 | noise  |
| SinBERT-large | gemini-2.5-pro       | 2e-05 |       0.8213 |              0.821  | -0.0004 |      0.0283 | noise  |
| SinBERT-large | gpt-4o               | 2e-05 |       0.7685 |              0.8054 |  0.037  |      0.0308 | yes    |
| SinhalaBERTo  | deepseek-v3          | 2e-05 |       0.7384 |              0.7758 |  0.0374 |      0.035  | yes    |
| SinhalaBERTo  | gemini-2.5-pro       | 2e-05 |       0.7636 |              0.8326 |  0.0691 |      0.0142 | yes    |
| SinhalaBERTo  | gpt-4o               | 2e-05 |       0.7509 |              0.7991 |  0.0481 |      0.0116 | yes    |
| XLM-R base    | deepseek-v3          | 2e-05 |       0.7818 |              0.8381 |  0.0562 |      0.0292 | yes    |
| XLM-R base    | gemini-2.5-pro       | 2e-05 |       0.8576 |              0.8687 |  0.0111 |      0.0464 | noise  |
| XLM-R base    | gpt-4o               | 2e-05 |       0.7644 |              0.87   |  0.1056 |      0.0326 | yes    |


## Training-size control

Same dev/test as the in-distribution runs; training cut to 4,500 rows (the size a held-out fold trains on). `cost_of_less_data_vs_mean` is the 3-seed in-distribution mean minus the size-control run; `mean_LODO_drop_vs_full` is the same mean minus the mean leave-one-domain-out score, for comparison.

| Model         |   n_train_full |   n_train_control |   indist_full_mean_3seeds |   indist_full_seed42 |   size_control_seed42 |   cost_of_less_data_vs_mean |   mean_LODO_holdout_f1 |   mean_LODO_drop_vs_full |
|:--------------|---------------:|------------------:|--------------------------:|---------------------:|----------------------:|----------------------------:|-----------------------:|-------------------------:|
| LaBSE         |           6294 |              4500 |                    0.8656 |               0.865  |                0.8281 |                      0.0375 |                 0.6685 |                   0.1971 |
| SinBERT-large |           6294 |              4500 |                    0.808  |               0.7938 |                0.8142 |                     -0.0062 |                 0.6647 |                   0.1433 |
| SinhalaBERTo  |           6294 |              4500 |                    0.8031 |               0.8081 |                0.7813 |                      0.0218 |                 0.586  |                   0.2171 |
| XLM-R base    |           6294 |              4500 |                    0.8599 |               0.8444 |                0.8585 |                      0.0014 |                 0.6889 |                   0.171  |
