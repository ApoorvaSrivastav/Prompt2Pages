# Step I2.1 — Contrast C Audit

**Final status: PASS_WITH_DOCUMENTED_LIMITATION**

## Estimator reused from A/B

- Estimator: Monroe-style Dirichlet-prior weighted log-odds z-score.
- `prior_strength`: `1.0`.
- `alpha_t = prior_strength * pooled_count / pooled_total`.
- `delta = log((related_count + alpha_t) / (related_total + prior_strength - alpha_t)) - log((unrelated_count + alpha_t) / (unrelated_total + prior_strength - alpha_t))`.
- `z = delta / sqrt(1/(related_count + alpha_t) + 1/(unrelated_count + alpha_t))`.
- Raw occurrences are contiguous lexical-token occurrences; chunk and parent-document supports are distinct-ID counts.
- Support is checked on distinct parent documents, matching A/B's document-frequency unit. Unigrams and contiguous bigrams are separate.
- Zero counts remain finite only when both classes meet support; otherwise the score is null and the reason is retained.
- A/B scores are copied as separate evidence columns and were not recomputed or combined with C.

## Effective support configuration

The existing I1/I2 configuration has minimum support 2 parent documents for
both `teaches` and `discusses`, for both unigrams and bigrams. Contrast C
reuses that labelled-seed threshold symmetrically for `related` and
`unrelated`; no new numeric cutoff was tuned or applied.

```json
{
  "related_min_parent_documents": {
    "bigram": 2,
    "unigram": 2
  },
  "rule_source": "reused Step I labeled-seed support threshold of 2 parent documents for teaches/discusses; applied symmetrically to the same human-labelled seed class family for unrelated",
  "support_unit": "distinct parent_document_id values; chunk support is reported separately",
  "unrelated_min_parent_documents": {
    "bigram": 2,
    "unigram": 2
  }
}
```

## Candidate table

| Measure | Value |
|---|---:|
| Candidate rows | 2195038 |
| Unigrams | 143066 |
| Bigrams | 2051972 |
| Scored C rows | 5792 |
| Insufficient-support rows | 2189246 |
| Related parent documents | 90 |
| Unrelated parent documents | 80 |

C score distribution: `{"count": 5792, "max": 9.829754728504497, "mean": -0.3104488224102203, "median": -0.42878713920908834, "min": -17.192640807188738}`

| Unit | Rows | Scored | Insufficient support | Score min | Median | Max | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unigram | 143,066 | 2,609 | 140,457 | -17.192641 | -0.253256 | 7.878606 | -0.277625 |
| Bigram | 2,051,972 | 3,183 | 2,048,789 | -15.794140 | -0.434818 | 9.829755 | -0.337353 |

## Limitations and scope stop

The 377 related and 173 unrelated chunks are a small labelled sample with
clustered parent-document support. Contrast C is lexical enrichment evidence,
not document-level predictive performance or corpus prevalence. No evaluation
slice, Step H prompt examples, FineWeb records, revised I3 classification,
clustering, human review, or lexicon freeze was performed.

The original I1/Step E text for one related chunk differs from canonical C5 by
the documented U+0010/U+0011 control characters. Contrast C uses the canonical
C5 text and the rebuilt input passes the C5 text/hash checks. This is retained
as a provenance limitation rather than silently attributed to the historical
I1 output.

Output hashes:
```json
{
  "candidate_table": {
    "path": "data/lexicon/i2_contrast_c_related_vs_unrelated_v1.parquet",
    "rows": 2195038,
    "sha256": "92231780e04dee6dfa4f0a811f71a5336db944fa3a69f6f48716790e1e466c71"
  },
  "configuration": {
    "path": "data/lexicon/i2_contrast_c_configuration_v1.json",
    "sha256": "d0d5a9386580c2b794380737a3decc6fc1bd471d3066cd0ff67c43bc68012bc8"
  }
}
```
