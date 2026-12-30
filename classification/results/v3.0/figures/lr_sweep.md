# Learning-rate sweep

Dev macro-F1, one run per rate (seed 42, up to 12 epochs, early stopping patience 2, batch 16). The best rate per model is what the main runs use.

| Model         |    lr |   dev_macro_f1 |   epochs_used | best   |
|:--------------|------:|---------------:|--------------:|:-------|
| XLM-R base    | 2e-05 |         0.8717 |             9 | True   |
| XLM-R base    | 3e-05 |         0.862  |             9 | False  |
| XLM-R base    | 5e-05 |         0.3333 |             3 | False  |
| SinhalaBERTo  | 2e-05 |         0.8163 |             5 | True   |
| SinhalaBERTo  | 3e-05 |         0.8152 |             7 | False  |
| SinhalaBERTo  | 5e-05 |         0.8156 |             5 | False  |
| LaBSE         | 2e-05 |         0.8496 |             4 | False  |
| LaBSE         | 3e-05 |         0.8474 |             4 | False  |
| LaBSE         | 5e-05 |         0.8662 |             5 | True   |
| SinBERT-large | 2e-05 |         0.8439 |             6 | True   |
| SinBERT-large | 3e-05 |         0.8347 |             4 | False  |
| SinBERT-large | 5e-05 |         0.823  |             4 | False  |
