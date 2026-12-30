# Stylometric and TF-IDF baselines

`raw` is Sinhala-HAT as published; `normalized` is the encoders' training corpus. Same train/dev/test split as the encoders.

## Stylometric logistic regression

| text       | feature_set   |   n_features |   dev_roc_auc |   test_roc_auc |   test_macro_f1 |   test_accuracy |
|:-----------|:--------------|-------------:|--------------:|---------------:|----------------:|----------------:|
| raw        | core_14       |           14 |        0.7487 |         0.7101 |          0.6574 |          0.6578 |
| raw        | full_15       |           15 |        0.7615 |         0.7194 |          0.6581 |          0.6585 |
| raw        | reduced_11    |           11 |        0.6837 |         0.6583 |          0.6197 |          0.6207 |
| normalized | core_14       |           14 |        0.7362 |         0.6951 |          0.6425 |          0.643  |
| normalized | full_15       |           15 |        0.7593 |         0.7152 |          0.6566 |          0.657  |
| normalized | reduced_11    |           11 |        0.6862 |         0.6624 |          0.6219 |          0.623  |


### Stylometric, full_15, test macro-F1 by domain

| text       |   news |   social_media |   wikipedia |
|:-----------|-------:|---------------:|------------:|
| normalized | 0.6974 |         0.5478 |      0.7223 |
| raw        | 0.6872 |         0.5542 |      0.7323 |


## TF-IDF logistic regression

| text       | features   |   C |   dev_macro_f1 |   test_macro_f1 |   test_accuracy |   test_roc_auc |
|:-----------|:-----------|----:|---------------:|----------------:|----------------:|---------------:|
| raw        | word_1_2   | 100 |         0.857  |          0.8443 |          0.8444 |         0.9291 |
| raw        | char_2_5   |  10 |         0.8385 |          0.836  |          0.8363 |         0.9237 |
| normalized | word_1_2   |  10 |         0.8539 |          0.8456 |          0.8459 |         0.9295 |
| normalized | char_2_5   |  10 |         0.843  |          0.8383 |          0.8385 |         0.9238 |


### TF-IDF, test macro-F1 by domain

|                            |   news |   social_media |   wikipedia |
|:---------------------------|-------:|---------------:|------------:|
| ('char_2_5', 'normalized') | 0.8909 |         0.7597 |      0.8627 |
| ('char_2_5', 'raw')        | 0.8889 |         0.753  |      0.8651 |
| ('word_1_2', 'normalized') | 0.895  |         0.7548 |      0.8872 |
| ('word_1_2', 'raw')        | 0.9012 |         0.7506 |      0.8799 |
