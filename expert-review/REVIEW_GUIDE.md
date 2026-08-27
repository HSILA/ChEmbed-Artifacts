# Expert review guide and metrics

This is the written version of the rubric shown on the application's `/guide` page.

## Review tasks

**Task A — synthetic query quality.** The reviewer sees a generated query and its source passage, then judges whether the passage answers the query and whether the query is specific, clear, realistic, and scientifically faithful.

**Task B — retrieval quality.** The reviewer sees a query, its designated gold passage, and the top ten retrieved passages. A *successful* case contains the gold passage in the top ten; an *unsuccessful* case does not. The reviewer applies the Task A judgments and additionally rates each non-gold result for relevance and identifies any near misses.

## Recorded judgments

| Field | Meaning |
|---|---|
| Answerability | Whether the provided passage answers the query from the available context. |
| Specificity, 1–5 | How closely the query is tied to the passage rather than being vague or broadly applicable. |
| Query quality, 1–5 | How natural, useful, and realistic the query is as a human search query. |
| Standalone clarity, 1–5 | Whether the query is understandable without missing references or hidden context. |
| Scientific validity, 1–5 | Whether the query is scientifically faithful to the passage. |
| Retrieved relevance, 1–3 | Task B label for each non-gold result: 1 not relevant, 2 somewhat relevant, 3 relevant. |
| Near miss | A non-gold result that is nevertheless strongly relevant and useful for the same information need. |
| Note | Optional reviewer explanation or qualification. |

For the 1–5 fields, higher scores indicate higher quality.

## Dashboard summaries

The dashboard reports completed items, the answerability rate, means and score distributions for each 1–5 field, and the number of reviewer notes. For Task B it also reports the share and average of the 1–3 relevance labels, average relevance by retrieval rank, the near-miss rank distribution, and the near-miss rate: the fraction of reviewed cases containing at least one near miss.

All summaries can be viewed overall or by the training-source and retrieval-success subsets used in the study.
