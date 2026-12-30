# Semantic preservation via embedding similarity

LaBSE cosine similarity and multilingual BERTScore F1 (xlm-roberta-base, no baseline rescaling), between each AI document and its paired human source. Both texts truncated to the first 500 words before scoring. Inference only, no fine-tuning.

## Mode B (paraphrase vs. its source) — the main result

### Overall

|         |    n |   labse_cosine_mean |   labse_cosine_std |   bertscore_f1_mean |   bertscore_f1_std |
|:--------|-----:|--------------------:|-------------------:|--------------------:|-------------------:|
| overall | 3297 |              0.9584 |             0.0351 |              0.9198 |             0.0321 |


### By domain

| domain       |    n |   labse_cosine_mean |   labse_cosine_std |   bertscore_f1_mean |   bertscore_f1_std |
|:-------------|-----:|--------------------:|-------------------:|--------------------:|-------------------:|
| news         |  897 |              0.9741 |             0.0243 |              0.9369 |             0.0297 |
| social_media | 1500 |              0.9467 |             0.0371 |              0.9152 |             0.0276 |
| wikipedia    |  900 |              0.9621 |             0.0338 |              0.9102 |             0.0346 |


### By generator

| generator      |    n |   labse_cosine_mean |   labse_cosine_std |   bertscore_f1_mean |   bertscore_f1_std |
|:---------------|-----:|--------------------:|-------------------:|--------------------:|-------------------:|
| deepseek-v3    | 1097 |              0.9634 |             0.0374 |              0.931  |             0.0341 |
| gemini-2.5-pro | 1100 |              0.9623 |             0.0292 |              0.9188 |             0.0255 |
| gpt-4o         | 1100 |              0.9495 |             0.0364 |              0.9095 |             0.0322 |


### By domain x generator

|                                    |   n |   labse_cosine_mean |   labse_cosine_std |   bertscore_f1_mean |   bertscore_f1_std |
|:-----------------------------------|----:|--------------------:|-------------------:|--------------------:|-------------------:|
| ('news', 'deepseek-v3')            | 297 |              0.9809 |             0.024  |              0.9513 |             0.0295 |
| ('news', 'gemini-2.5-pro')         | 300 |              0.9781 |             0.0164 |              0.9355 |             0.0211 |
| ('news', 'gpt-4o')                 | 300 |              0.9634 |             0.0273 |              0.924  |             0.0311 |
| ('social_media', 'deepseek-v3')    | 500 |              0.9455 |             0.0408 |              0.9164 |             0.0278 |
| ('social_media', 'gemini-2.5-pro') | 500 |              0.9506 |             0.0324 |              0.9163 |             0.0254 |
| ('social_media', 'gpt-4o')         | 500 |              0.944  |             0.0374 |              0.913  |             0.0295 |
| ('wikipedia', 'deepseek-v3')       | 300 |              0.9759 |             0.0279 |              0.9352 |             0.0366 |
| ('wikipedia', 'gemini-2.5-pro')    | 300 |              0.9658 |             0.0251 |              0.9064 |             0.0207 |
| ('wikipedia', 'gpt-4o')            | 300 |              0.9447 |             0.039  |              0.889  |             0.0273 |


## Mode A (title-conditioned) vs. the SAME paired human document — lower-similarity reference

Mode A never saw this document, only its title. Low similarity here is expected and is what makes the Mode B numbers above meaningful, not a paraphrase-quality result on its own.

### Overall

|         |    n |   labse_cosine_mean |   labse_cosine_std |   bertscore_f1_mean |   bertscore_f1_std |
|:--------|-----:|--------------------:|-------------------:|--------------------:|-------------------:|
| overall | 1200 |              0.7934 |             0.0743 |              0.8421 |             0.0186 |


### By domain

| domain    |   n |   labse_cosine_mean |   labse_cosine_std |   bertscore_f1_mean |   bertscore_f1_std |
|:----------|----:|--------------------:|-------------------:|--------------------:|-------------------:|
| news      | 600 |              0.775  |             0.0692 |              0.8473 |             0.0179 |
| wikipedia | 600 |              0.8118 |             0.0747 |              0.8368 |             0.0179 |


## Note

Named-entity retention was not computed here (no Sinhala NER tool identified).
