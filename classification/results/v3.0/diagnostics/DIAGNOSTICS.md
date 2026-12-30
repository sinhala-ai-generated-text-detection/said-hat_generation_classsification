# Artefact diagnostics

Corpus: 8994 documents (4497 human / 4497 AI), across domains ['news', 'social_media', 'wikipedia'].

## Single-feature ROC-AUC (overall, sorted by |AUC-0.5|)

| feature                 |    auc |   auc_abs | higher_in   | likely_artifact   |    n |
|:------------------------|-------:|----------:|:------------|:------------------|-----:|
| punct__(                | 0.3908 |    0.6092 | human       | False             | 8994 |
| punct__)                | 0.392  |    0.608  | human       | False             | 8994 |
| digit_count             | 0.4073 |    0.5927 | human       | False             | 8994 |
| punct__,                | 0.5798 |    0.5798 | AI          | False             | 8994 |
| punct__-                | 0.4457 |    0.5543 | human       | False             | 8994 |
| latin_token_count       | 0.455  |    0.545  | human       | False             | 8994 |
| latin_char_ratio        | 0.4556 |    0.5444 | human       | False             | 8994 |
| doc_len_words           | 0.4589 |    0.5411 | human       | False             | 8994 |
| doc_len_chars           | 0.4598 |    0.5402 | human       | False             | 8994 |
| date_pattern_count      | 0.4626 |    0.5374 | human       | False             | 8994 |
| punct_density           | 0.5346 |    0.5346 | AI          | False             | 8994 |
| punct__:                | 0.4729 |    0.5271 | human       | False             | 8994 |
| punct__.                | 0.4746 |    0.5254 | human       | False             | 8994 |
| punct__/                | 0.4764 |    0.5236 | human       | False             | 8994 |
| punct__?                | 0.4855 |    0.5145 | human       | False             | 8994 |
| punct__"                | 0.5118 |    0.5118 | AI          | False             | 8994 |
| punct__%                | 0.4909 |    0.5091 | human       | False             | 8994 |
| punct__;                | 0.4909 |    0.5091 | human       | False             | 8994 |
| punct__=                | 0.4949 |    0.5051 | human       | False             | 8994 |
| punct__+                | 0.4954 |    0.5046 | human       | False             | 8994 |
| punct__]                | 0.4959 |    0.5041 | human       | False             | 8994 |
| punct__[                | 0.4959 |    0.5041 | human       | False             | 8994 |
| punct__*                | 0.4961 |    0.5039 | human       | False             | 8994 |
| punct__!                | 0.4969 |    0.5031 | human       | False             | 8994 |
| punct__&                | 0.4977 |    0.5023 | human       | False             | 8994 |
| punct__`                | 0.498  |    0.502  | human       | False             | 8994 |
| punct__'                | 0.4985 |    0.5015 | human       | False             | 8994 |
| emoji_count             | 0.4986 |    0.5014 | human       | False             | 8994 |
| punct__|                | 0.4987 |    0.5013 | human       | False             | 8994 |
| punct___                | 0.4988 |    0.5012 | human       | False             | 8994 |
| punct__#                | 0.4992 |    0.5008 | human       | False             | 8994 |
| punct__>                | 0.4992 |    0.5008 | human       | False             | 8994 |
| wiki_markup_token_count | 0.4994 |    0.5006 | human       | False             | 8994 |
| has_wiki_markup         | 0.4994 |    0.5006 | human       | False             | 8994 |
| punct__@                | 0.4996 |    0.5004 | human       | False             | 8994 |
| punct__~                | 0.4996 |    0.5004 | human       | False             | 8994 |
| punct__\                | 0.4997 |    0.5003 | human       | False             | 8994 |
| punct__<                | 0.4997 |    0.5003 | human       | False             | 8994 |
| punct__^                | 0.4998 |    0.5002 | human       | False             | 8994 |
| punct__}                | 0.4998 |    0.5002 | human       | False             | 8994 |
| punct__{                | 0.4999 |    0.5001 | human       | False             | 8994 |
| punct__$                | 0.5    |    0.5    | human       | False             | 8994 |


## Features flagged as likely artifacts (|AUC| >= 0.8)

None.


## Single-feature AUC by domain (base features only)

| feature                 |   news |   social_media |   wikipedia |
|:------------------------|-------:|---------------:|------------:|
| date_pattern_count      |  0.537 |          0.501 |       0.582 |
| digit_count             |  0.657 |          0.517 |       0.658 |
| doc_len_chars           |  0.573 |          0.5   |       0.614 |
| doc_len_words           |  0.573 |          0.502 |       0.615 |
| emoji_count             |  0.5   |          0.5   |       0.504 |
| has_wiki_markup         |  0.501 |          0.5   |       0.501 |
| latin_char_ratio        |  0.516 |          0.505 |       0.633 |
| latin_token_count       |  0.517 |          0.503 |       0.631 |
| punct_density           |  0.634 |          0.5   |       0.546 |
| wiki_markup_token_count |  0.501 |          0.5   |       0.501 |


## Single-feature AUC by domain x generation mode, vs. that domain's human text (base features only)

| feature                 |   ('news', 'mode_a') |   ('news', 'mode_b') |   ('social_media', 'mode_b') |   ('wikipedia', 'mode_a') |   ('wikipedia', 'mode_b') |
|:------------------------|---------------------:|---------------------:|-----------------------------:|--------------------------:|--------------------------:|
| date_pattern_count      |                0.585 |                0.506 |                        0.501 |                     0.686 |                     0.514 |
| digit_count             |                0.852 |                0.527 |                        0.517 |                     0.835 |                     0.54  |
| doc_len_chars           |                0.591 |                0.56  |                        0.5   |                     0.708 |                     0.551 |
| doc_len_words           |                0.594 |                0.56  |                        0.502 |                     0.717 |                     0.547 |
| emoji_count             |                0.5   |                0.5   |                        0.5   |                     0.505 |                     0.504 |
| has_wiki_markup         |                0.501 |                0.501 |                        0.5   |                     0.501 |                     0.501 |
| latin_char_ratio        |                0.529 |                0.507 |                        0.505 |                     0.706 |                     0.585 |
| latin_token_count       |                0.531 |                0.507 |                        0.503 |                     0.705 |                     0.581 |
| punct_density           |                0.606 |                0.653 |                        0.5   |                     0.505 |                     0.58  |
| wiki_markup_token_count |                0.501 |                0.501 |                        0.5   |                     0.501 |                     0.501 |


## Wikipedia markup — HUMAN side, by domain

| domain       |   n_docs |   n_with_markup |   pct_with_markup |   mean_markup_tokens |
|:-------------|---------:|----------------:|------------------:|---------------------:|
| news         |     1497 |               2 |              0.13 |               0.0013 |
| social_media |     1500 |               0 |              0    |               0      |
| wikipedia    |     1500 |               7 |              0.47 |               0.0053 |


## Wikipedia markup — AI side, by domain (for comparison)

| domain       |   n_docs |   n_with_markup |   pct_with_markup |
|:-------------|---------:|----------------:|------------------:|
| news         |     1497 |               0 |              0    |
| social_media |     1500 |               0 |              0    |
| wikipedia    |     1500 |               4 |              0.27 |


## Mean feature value per class per domain

|                     |   latin_char_ratio |   latin_token_count |   emoji_count |   digit_count |   date_pattern_count |   has_wiki_markup |   wiki_markup_token_count |   punct_density |   doc_len_words |   doc_len_chars |
|:--------------------|-------------------:|--------------------:|--------------:|--------------:|---------------------:|------------------:|--------------------------:|----------------:|----------------:|----------------:|
| ('news', 0)         |             0.0021 |              0.7715 |        0      |       10.3113 |               0.4823 |            0.0013 |                    0.0013 |          0.0876 |        202.412  |        1315.82  |
| ('news', 1)         |             0.0013 |              0.2057 |        0      |        5.1516 |               0.2164 |            0      |                    0      |          0.0988 |        126.518  |         829.277 |
| ('social_media', 0) |             0      |              0      |        0      |        0      |               0      |            0      |                    0      |          0      |         35.2    |         229.663 |
| ('social_media', 1) |             0.0003 |              0.0127 |        0      |        0.1707 |               0.0013 |            0      |                    0      |          0      |         32.9513 |         215.637 |
| ('wikipedia', 0)    |             0.0191 |             10.5993 |        0.0913 |       52.7933 |               4.0187 |            0.0047 |                    0.0053 |          0.1511 |        414.695  |        2730.38  |
| ('wikipedia', 1)    |             0.0062 |              2.6627 |        0.0073 |       21.2413 |               1.8453 |            0.0027 |                    0.0033 |          0.1483 |        255.543  |        1683.59  |


## Mean feature value per generation mode

| generation_mode   |   latin_char_ratio |   latin_token_count |   emoji_count |   digit_count |   date_pattern_count |   has_wiki_markup |   wiki_markup_token_count |   punct_density |   doc_len_words |   doc_len_chars |
|:------------------|-------------------:|--------------------:|--------------:|--------------:|---------------------:|------------------:|--------------------------:|----------------:|----------------:|----------------:|
| human             |             0.0071 |              3.7923 |        0.0305 |       21.042  |               1.501  |            0.002  |                    0.0022 |          0.0796 |         217.446 |        1425.36  |
| mode_a            |             0.0015 |              0.5192 |        0.0017 |        1.5233 |               0.1733 |            0.0008 |                    0.0008 |          0.1114 |         160.542 |        1070.68  |
| mode_b            |             0.003  |              1.1216 |        0.0027 |       11.5262 |               0.8753 |            0.0009 |                    0.0012 |          0.0718 |         130.267 |         850.912 |
