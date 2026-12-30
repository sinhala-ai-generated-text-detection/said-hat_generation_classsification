# Task 2: generator attribution

Chance macro-F1 is 0.333.

| phase             | Model         |   accuracy_mean |   accuracy_std |   accuracy_count |   macro_f1_mean |   macro_f1_std |   macro_f1_count |
|:------------------|:--------------|----------------:|---------------:|-----------------:|----------------:|---------------:|-----------------:|
| first100          | LaBSE         |          0.7321 |         0.0133 |                5 |          0.7316 |         0.0141 |                5 |
| first250          | LaBSE         |          0.7573 |         0.0134 |                5 |          0.7568 |         0.0134 |                5 |
| lodo_news         | LaBSE         |          0.7119 |       nan      |                1 |          0.7117 |       nan      |                1 |
| lodo_news         | SinBERT-large |          0.5926 |       nan      |                1 |          0.5899 |       nan      |                1 |
| lodo_social_media | LaBSE         |          0.4298 |       nan      |                1 |          0.3689 |       nan      |                1 |
| lodo_social_media | SinBERT-large |          0.2939 |       nan      |                1 |          0.2018 |       nan      |                1 |
| lodo_wikipedia    | LaBSE         |          0.8235 |       nan      |                1 |          0.8267 |       nan      |                1 |
| lodo_wikipedia    | SinBERT-large |          0.6029 |       nan      |                1 |          0.5819 |       nan      |                1 |
| main              | LaBSE         |          0.7523 |         0.0196 |                5 |          0.7513 |         0.0198 |                5 |
| main              | MuRIL         |          0.3259 |         0.0131 |                5 |          0.2054 |         0.0607 |                5 |
| main              | SinBERT-large |          0.6418 |         0.0194 |                5 |          0.634  |         0.0206 |                5 |
| main              | SinBERT-small |          0.6338 |         0.0219 |                5 |          0.6256 |         0.0253 |                5 |
| main              | XLM-R         |          0.6907 |         0.0915 |                5 |          0.6878 |         0.0895 |                5 |
| main              | mBERT         |          0.432  |         0.0704 |                5 |          0.4086 |         0.0892 |                5 |
| xlmr_low_lr       | XLM-R         |          0.6619 |         0.0608 |                5 |          0.6556 |         0.0659 |                5 |

## Truncation

| Model         |   share_over_512_tokens |
|:--------------|------------------------:|
| LaBSE         |                  0.1179 |
| SinBERT-large |                  0.3911 |
| SinBERT-small |                  0.3911 |
| XLM-R         |                  0.1339 |
| mBERT         |                  0.0463 |
| MuRIL         |                  0.0456 |
