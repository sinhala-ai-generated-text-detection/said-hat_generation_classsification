# Stylometric effect sizes (Cohen's d)

14 core stylometric features x 3 domains x 3 generators, on Sinhala-HAT as published. Each cell: that generator's AI documents in that domain (Mode A + Mode B pooled) vs. ALL human documents of that domain. **d = (AI mean - human mean) / pooled SD — positive d means the feature is higher in AI text.** The `_human_minus_ai` files use the opposite sign.

## Pooled over all domains and generators

| feature             |   cohens_d_ai_minus_human |   cohens_d_human_minus_ai |   n_ai |   n_human |
|:--------------------|--------------------------:|--------------------------:|-------:|----------:|
| ttr                 |                    0.3146 |                   -0.3146 |   4497 |      4497 |
| mattr               |                    0.3258 |                   -0.3258 |   4497 |      4497 |
| stem_ttr            |                    0.3019 |                   -0.3019 |   4497 |      4497 |
| herdan_c            |                    0.3233 |                   -0.3233 |   4497 |      4497 |
| ttr_inflation       |                    0.2398 |                   -0.2398 |   4497 |      4497 |
| bigram_diversity    |                    0.3578 |                   -0.3578 |   4497 |      4497 |
| trigram_diversity   |                    0.2882 |                   -0.2882 |   4497 |      4497 |
| avg_word_length     |                    0.0044 |                   -0.0044 |   4497 |      4497 |
| avg_sentence_length |                   -0.0945 |                    0.0945 |   4497 |      4497 |
| sentence_length_sd  |                   -0.2662 |                    0.2662 |   4497 |      4497 |
| punct_density       |                    0.0344 |                   -0.0344 |   4497 |      4497 |
| fertility           |                   -0.2773 |                    0.2773 |   4497 |      4497 |
| doc_len_words       |                   -0.2284 |                    0.2284 |   4497 |      4497 |
| doc_len_chars       |                   -0.2331 |                    0.2331 |   4497 |      4497 |


## Full grid (AI - human)

| feature             |   ('news', 'deepseek-v3') |   ('news', 'gemini-2.5-pro') |   ('news', 'gpt-4o') |   ('social_media', 'deepseek-v3') |   ('social_media', 'gemini-2.5-pro') |   ('social_media', 'gpt-4o') |   ('wikipedia', 'deepseek-v3') |   ('wikipedia', 'gemini-2.5-pro') |   ('wikipedia', 'gpt-4o') |
|:--------------------|--------------------------:|-----------------------------:|---------------------:|----------------------------------:|-------------------------------------:|-----------------------------:|-------------------------------:|----------------------------------:|--------------------------:|
| ttr                 |                     0.291 |                        0.613 |                0.828 |                             0.208 |                                0.388 |                        0.356 |                         -0.044 |                             0.228 |                     0.84  |
| mattr               |                     0.096 |                        0.668 |                0.614 |                             0.214 |                                0.394 |                        0.354 |                         -0.13  |                             0.473 |                     0.551 |
| stem_ttr            |                     0.29  |                        0.583 |                0.822 |                             0.168 |                                0.384 |                        0.363 |                         -0.046 |                             0.204 |                     0.846 |
| herdan_c            |                     0.257 |                        0.638 |                0.764 |                             0.234 |                                0.404 |                        0.36  |                         -0.186 |                             0.232 |                     0.705 |
| ttr_inflation       |                     0.294 |                        0.411 |                0.661 |                             0.09  |                                0.171 |                        0.172 |                          0.01  |                             0.031 |                     0.692 |
| bigram_diversity    |                     0.319 |                        0.569 |                0.622 |                             0.211 |                                0.299 |                        0.292 |                         -0.128 |                             0.292 |                     0.602 |
| trigram_diversity   |                     0.287 |                        0.401 |                0.426 |                             0.136 |                                0.214 |                        0.2   |                         -0.074 |                             0.25  |                     0.406 |
| avg_word_length     |                    -0.133 |                        0.049 |                0.184 |                            -0.042 |                                0.116 |                        0.061 |                         -0.093 |                            -0.149 |                     0.088 |
| avg_sentence_length |                    -0.257 |                        0.016 |               -0.339 |                             0.011 |                               -0.075 |                       -0.186 |                         -0.104 |                            -0.062 |                    -0.107 |
| sentence_length_sd  |                    -0.464 |                       -0.52  |               -0.54  |                           nan     |                              nan     |                      nan     |                         -0.316 |                            -0.289 |                    -0.322 |
| punct_density       |                     0.122 |                        0.163 |                0.432 |                           nan     |                              nan     |                      nan     |                         -0.059 |                             0.008 |                    -0.045 |
| fertility           |                    -0.409 |                       -0.419 |                0.062 |                            -0.284 |                               -0.158 |                       -0.11  |                         -0.457 |                            -0.558 |                    -0.346 |
| doc_len_words       |                    -0.272 |                       -0.194 |               -0.373 |                             0.011 |                               -0.075 |                       -0.186 |                         -0.263 |                            -0.146 |                    -0.386 |
| doc_len_chars       |                    -0.275 |                       -0.192 |               -0.369 |                             0.003 |                               -0.067 |                       -0.18  |                         -0.274 |                            -0.157 |                    -0.395 |


## 15 largest effects by |d|

| domain    | generator      | feature          |   cohens_d |   n_ai |   n_human |   ai_mean |   human_mean |
|:----------|:---------------|:-----------------|-----------:|-------:|----------:|----------:|-------------:|
| wikipedia | gpt-4o         | stem_ttr         |     0.8463 |    500 |      1500 |    0.7675 |       0.6798 |
| wikipedia | gpt-4o         | ttr              |     0.8405 |    500 |      1500 |    0.7879 |       0.7019 |
| news      | gpt-4o         | ttr              |     0.8284 |    500 |      1497 |    0.8496 |       0.7515 |
| news      | gpt-4o         | stem_ttr         |     0.8217 |    500 |      1497 |    0.8314 |       0.7323 |
| news      | gpt-4o         | herdan_c         |     0.7641 |    500 |      1497 |    0.9638 |       0.94   |
| wikipedia | gpt-4o         | herdan_c         |     0.705  |    500 |      1500 |    0.9534 |       0.9361 |
| wikipedia | gpt-4o         | ttr_inflation    |     0.6917 |    500 |      1500 |    0.8658 |       0.7982 |
| news      | gemini-2.5-pro | mattr            |     0.6684 |    500 |      1497 |    0.9175 |       0.8824 |
| news      | gpt-4o         | ttr_inflation    |     0.6611 |    500 |      1497 |    0.928  |       0.85   |
| news      | gemini-2.5-pro | herdan_c         |     0.6375 |    500 |      1497 |    0.96   |       0.94   |
| news      | gpt-4o         | bigram_diversity |     0.6215 |    500 |      1497 |    0.9739 |       0.9146 |
| news      | gpt-4o         | mattr            |     0.6135 |    500 |      1497 |    0.9154 |       0.8824 |
| news      | gemini-2.5-pro | ttr              |     0.6126 |    500 |      1497 |    0.826  |       0.7515 |
| wikipedia | gpt-4o         | bigram_diversity |     0.6022 |    500 |      1500 |    0.97   |       0.931  |
| news      | gemini-2.5-pro | stem_ttr         |     0.5827 |    500 |      1497 |    0.8047 |       0.7323 |
