# Binary detection — in-distribution and leave-one-domain-out

Normalized Sinhala-HAT, test split (675 pairs). In-distribution: mean and seed std over 3 seeds at the dev-selected LR; 95% CI from a pair-clustered bootstrap (5,000 resamples, test-set sampling only).

## In-distribution: test macro-F1

| Model         |    lr |   n_seeds |   test_macro_f1_mean |   seed_std |   ci95_low |   ci95_high |   dev_macro_f1_mean |
|:--------------|------:|----------:|---------------------:|-----------:|-----------:|------------:|--------------------:|
| XLM-R base    | 2e-05 |         3 |               0.8599 |     0.0146 |     0.8445 |      0.875  |              0.8683 |
| SinhalaBERTo  | 2e-05 |         3 |               0.8031 |     0.0058 |     0.786  |      0.8202 |              0.8137 |
| LaBSE         | 5e-05 |         3 |               0.8656 |     0.0016 |     0.8497 |      0.8807 |              0.8789 |
| SinBERT-large | 2e-05 |         3 |               0.808  |     0.0124 |     0.7906 |      0.8251 |              0.8304 |


## In-distribution: by domain

| Model         |   news |   social_media |   wikipedia |
|:--------------|-------:|---------------:|------------:|
| LaBSE         | 0.8956 |         0.8009 |      0.9019 |
| SinBERT-large | 0.857  |         0.7392 |      0.8252 |
| SinhalaBERTo  | 0.8429 |         0.7302 |      0.8366 |
| XLM-R base    | 0.9073 |         0.7744 |      0.8978 |


## Leave-one-domain-out (single seed 42)

`indist_same_slice` is the in-distribution 3-seed score on the held-out domain's test slice. `real` marks a drop larger than twice the larger of that slice's seed spread and the model's overall seed std.

| Model         | held_out     |    lr |   holdout_f1 |   indist_same_slice |   drop |   threshold | real   |
|:--------------|:-------------|------:|-------------:|--------------------:|-------:|------------:|:-------|
| XLM-R base    | news         | 2e-05 |       0.8102 |              0.9073 | 0.0971 |      0.0292 | yes    |
| XLM-R base    | social_media | 2e-05 |       0.4328 |              0.7744 | 0.3416 |      0.0767 | yes    |
| XLM-R base    | wikipedia    | 2e-05 |       0.8238 |              0.8978 | 0.074  |      0.0292 | yes    |
| SinhalaBERTo  | news         | 2e-05 |       0.7168 |              0.8429 | 0.1261 |      0.0281 | yes    |
| SinhalaBERTo  | social_media | 2e-05 |       0.3348 |              0.7302 | 0.3954 |      0.0201 | yes    |
| SinhalaBERTo  | wikipedia    | 2e-05 |       0.7064 |              0.8366 | 0.1301 |      0.0199 | yes    |
| LaBSE         | news         | 5e-05 |       0.7939 |              0.8956 | 0.1017 |      0.0046 | yes    |
| LaBSE         | social_media | 5e-05 |       0.3998 |              0.8009 | 0.4011 |      0.0131 | yes    |
| LaBSE         | wikipedia    | 5e-05 |       0.8117 |              0.9019 | 0.0902 |      0.017  | yes    |
| SinBERT-large | news         | 2e-05 |       0.741  |              0.857  | 0.116  |      0.0462 | yes    |
| SinBERT-large | social_media | 2e-05 |       0.6402 |              0.7392 | 0.099  |      0.0412 | yes    |
| SinBERT-large | wikipedia    | 2e-05 |       0.6128 |              0.8252 | 0.2124 |      0.0356 | yes    |
