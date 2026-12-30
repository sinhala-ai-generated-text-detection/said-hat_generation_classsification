# Learning-rate check on a held-out Wikipedia fold

XLM-R base, trained on news + social media (75/25 pair-grouped re-split, seed 42), one run per rate — read as point estimates, not means.

| Model      | held_out   |    lr |   dev_macro_f1 |   test_macro_f1 |
|:-----------|:-----------|------:|---------------:|----------------:|
| XLM-R base | wikipedia  | 2e-05 |         0.852  |          0.8047 |
| XLM-R base | wikipedia  | 3e-05 |         0.8479 |          0.789  |
| XLM-R base | wikipedia  | 5e-05 |         0.3333 |          0.3333 |


Dev macro-F1 spread across the three rates: 0.5187. Best rate on this fold's own dev: 2e-05 (dev 0.8520, unseen-wikipedia test 0.8047).
