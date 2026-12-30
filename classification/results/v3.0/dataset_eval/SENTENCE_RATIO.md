# Sentence-count ratio

Mode B (paraphrase) pairs: n=3297. Ratio = AI sentence count / human-source sentence count, sentences counted with the deterministic Sinhala segmenter (abbreviation/decimal/initial/quote-aware). Word-count ratio is included alongside as a cross-check against the already-reported 0.89-0.99 figure.

## Overall (Mode B)

|         |    n |   sentence_ratio_mean |   sentence_ratio_median |   sentence_ratio_std |   word_ratio_mean |   word_ratio_median |
|:--------|-----:|----------------------:|------------------------:|---------------------:|------------------:|--------------------:|
| overall | 3297 |                1.1075 |                       1 |               1.7074 |            0.9568 |               0.965 |


## By domain (Mode B)

| domain       |    n |   sentence_ratio_mean |   sentence_ratio_median |   sentence_ratio_std |   word_ratio_mean |   word_ratio_median |
|:-------------|-----:|----------------------:|------------------------:|---------------------:|------------------:|--------------------:|
| news         |  897 |                1.0029 |                       1 |               0.954  |            0.8947 |              0.9437 |
| social_media | 1500 |                1      |                       1 |               0      |            0.993  |              0.9728 |
| wikipedia    |  900 |                1.3908 |                       1 |               3.1097 |            0.9584 |              0.9796 |


## By generator (Mode B)

| generator      |    n |   sentence_ratio_mean |   sentence_ratio_median |   sentence_ratio_std |   word_ratio_mean |   word_ratio_median |
|:---------------|-----:|----------------------:|------------------------:|---------------------:|------------------:|--------------------:|
| deepseek-v3    | 1097 |                1.1551 |                       1 |               1.6291 |            1.0117 |              1      |
| gemini-2.5-pro | 1100 |                1.1599 |                       1 |               2.0743 |            1.0258 |              1      |
| gpt-4o         | 1100 |                1.0074 |                       1 |               1.3335 |            0.833  |              0.8703 |


## By domain x generator (Mode B)

|                                    |   n |   sentence_ratio_mean |   sentence_ratio_median |   sentence_ratio_std |   word_ratio_mean |   word_ratio_median |
|:-----------------------------------|----:|----------------------:|------------------------:|---------------------:|------------------:|--------------------:|
| ('news', 'deepseek-v3')            | 297 |                1.0965 |                  1      |               1.5456 |            0.9215 |              0.9764 |
| ('news', 'gemini-2.5-pro')         | 300 |                0.9871 |                  1      |               0.4164 |            0.9638 |              0.9824 |
| ('news', 'gpt-4o')                 | 300 |                0.926  |                  1      |               0.4171 |            0.7991 |              0.8573 |
| ('social_media', 'deepseek-v3')    | 500 |                1      |                  1      |               0      |            1.0644 |              1.0345 |
| ('social_media', 'gemini-2.5-pro') | 500 |                1      |                  1      |               0      |            0.9965 |              1      |
| ('social_media', 'gpt-4o')         | 500 |                1      |                  1      |               0      |            0.9181 |              0.9221 |
| ('wikipedia', 'deepseek-v3')       | 300 |                1.4717 |                  1.0253 |               2.6868 |            1.0134 |              0.9991 |
| ('wikipedia', 'gemini-2.5-pro')    | 300 |                1.5994 |                  1      |               3.9211 |            1.1367 |              1.0601 |
| ('wikipedia', 'gpt-4o')            | 300 |                1.1013 |                  0.8182 |               2.5192 |            0.7251 |              0.7133 |


## For context: Mode A (title-conditioned), vs. the same paired human document

Mode A does not paraphrase this document — it was written from only the title. Included as a reference point only.

|                  |    n |   sentence_ratio_mean |   sentence_ratio_median |   sentence_ratio_std |   word_ratio_mean |   word_ratio_median |
|:-----------------|-----:|----------------------:|------------------------:|---------------------:|------------------:|--------------------:|
| overall (mode A) | 1200 |                0.8975 |                    0.75 |               0.9207 |            0.7225 |              0.7292 |

| domain    |   n |   sentence_ratio_mean |   sentence_ratio_median |   sentence_ratio_std |   word_ratio_mean |   word_ratio_median |
|:----------|----:|----------------------:|------------------------:|---------------------:|------------------:|--------------------:|
| news      | 600 |                0.9793 |                  1      |               0.5902 |            0.7955 |              0.7941 |
| wikipedia | 600 |                0.8158 |                  0.6364 |               1.1555 |            0.6495 |              0.6711 |
