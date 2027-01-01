# Task 1: decoder models, zero-shot and few-shot

Test split, macro-F1; chance is 0.50. `f1_default` uses P(AI) >= 0.5, `f1_tuned` a threshold chosen on dev. Few-shot rows average 3 draws of the examples. Per-domain columns use the tuned threshold.

| Model        | setting   |   threshold |    auc |   f1_default |   f1_tuned |   accuracy_tuned |   share_called_ai |   f1_news |   f1_social_media |   f1_wikipedia |
|:-------------|:----------|------------:|-------:|-------------:|-----------:|-----------------:|------------------:|----------:|------------------:|---------------:|
| Llama-3.1-8B | few-shot  |      0.0813 | 0.49   |       0.348  |     0.4899 |           0.4933 |            0.0281 |    0.5038 |            0.4797 |         0.4719 |
| Llama-3.1-8B | zero-shot |      0.0953 | 0.4546 |       0.3954 |     0.4665 |           0.4667 |            0.1163 |    0.455  |            0.4389 |         0.4291 |
| Qwen3.5-27B  | zero-shot |      0.8933 | 0.5701 |       0.3807 |     0.5689 |           0.5689 |            0.9207 |    0.6824 |            0.4222 |         0.4275 |
