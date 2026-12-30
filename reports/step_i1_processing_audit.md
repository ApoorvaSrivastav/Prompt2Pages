# Step I1 — Text Processing Audit

Status: **PASS — processed output written**

## Inputs

The exact input artifacts and SHA-256 values are recorded in
`data/lexicon/i1_input_manifest.json`. The Step E input is the frozen
`seed_labels_v1` output; only `teaches` and `discusses` rows were admitted.
Unrelated and borderline rows were excluded before processing. The prompt
input is the approved H4 canonical prompt-chunk artifact, verified through the
completed H5 manifest. The FineWeb input is the completed A2 seed slice only;
the evaluation slice was not read.

| Corpus | Rows |
|---|---:|
| Step E teaches | 88 |
| Step E discusses | 289 |
| H4 verified prompts | 133559 |
| A2 FineWeb seed background | 5000 |

## Frozen processing rules

- Unicode normalization: NFC.
- Case: Unicode `casefold`.
- Whitespace: CRLF/CR normalized, then whitespace runs collapsed to one ASCII
  space and outer whitespace stripped.
- Punctuation, quotes, brackets, braces, colons, semicolons, backticks,
  slashes, underscores, hyphens, Markdown, and code are retained as text and
  lexical tokens. E5 tokenization is not modified or reused for lexical terms.
- Lexical tokens use one shared Unicode regex for all four corpora:
  word tokens with internal hyphen/slash/underscore groups, plus standalone
  non-whitespace syntax characters. Unigrams are unique token values per
  record; bigrams are unique contiguous token pairs per record.
- Boilerplate removal is limited to exact standalone navigation/cookie chrome
  lines. Every removal is recorded in the per-record provenance field.
- Original text is preserved byte-for-byte as decoded input text in a separate
  field; normalized text and hashes are separate fields.

## Support thresholds (configured before ranking)

```json
{"bigram_min_docs": {"discusses": 2, "teaches": 2}, "fineweb_bigram_min_docs": 3, "fineweb_unigram_min_docs": 5, "prior_strength": 1.0, "prompt_bigram_min_docs": 3, "prompt_unigram_min_docs": 5, "unigram_min_docs": {"discusses": 2, "teaches": 2}}
```

Single-document terms are retained in the candidate evidence table with a
false support flag, but receive no contrast score for that contrast. These
thresholds were not selected using evaluation data.

## Outputs and integrity

- Processed records: `data/lexicon/i1_processed_records.parquet`
- Processed records SHA-256: `bd91c97dd8b943731cf0d8ae05c5f0d8ebcb6517baaf4a7ad229ae961e54c283`
- Input manifest: `data/lexicon/i1_input_manifest.json`
- Configuration: `data/lexicon/i1_processing_config.json`
- Processed rows: `138936`
- Missing/malformed records: **0** (the run fails closed on missing required
  fields, empty text, duplicate IDs, or hash/provenance mismatches)
- Boilerplate exclusions: `0`

## Scope boundary

This report covers I1 only. No centroid construction, candidate selection,
term acceptance/rejection, lexicon freezing, Stage-1 filtering, or evaluation
data processing was performed.

# Step I2 — Lexical Contrast Audit

## Method

Contrast A compares Step E `teaches` against Step E `discusses`. Contrast B
compares H4 verified prompts against the A2 FineWeb 5k seed background. For
each unit, raw occurrence counts, distinct-document frequency, and distinct-
chunk frequency are retained independently.

For corpus A/B and term t, let y1/y2 be raw occurrence counts, n1/n2 be total
unigram or bigram occurrences, and c1/c2 be the pooled term count. The shared
Dirichlet prior is `alpha_t = prior_strength * c_pooled / n_pooled`, with
`prior_strength = 1.0`. The reported score is
the weighted log-odds z-score:

`delta = log((y1 + alpha_t)/(n1 + alpha0 - alpha_t)) -
 log((y2 + alpha_t)/(n2 + alpha0 - alpha_t))`

`z = delta / sqrt(1/(y1 + alpha_t) + 1/(y2 + alpha_t))`.

Positive scores indicate relative enrichment in the first corpus; negative
scores indicate relative enrichment in the comparison corpus. No score is
combined across contrasts.

## Candidate table

- Candidate table: `data/lexicon/lexicon_candidates.parquet`
- Candidate SHA-256: `0d04fd50e533a24fd6b56c3d107b0b0fa19f05dfffb090f4b6d1ba15832fd61c`
- Candidate rows: `2179249`
- Unit counts: `{"bigram": 2037960, "unigram": 141289}`
- Contrast A scored counts by unit: `{"bigram": 1714, "unigram": 1545}`
- Contrast B scored counts by unit: `{"bigram": 73492, "unigram": 14001}`
- Score distributions A: `{"bigram": {"count": 1714, "max": 8.588576173138943, "mean": 0.7760063375238132, "median": 0.8144368505623663, "min": -10.119632729473235}, "unigram": {"count": 1545, "max": 16.19774855639194, "mean": 0.7162003379693023, "median": 0.7526005199647864, "min": -11.550986685296932}}`
- Score distributions B: `{"bigram": {"count": 73492, "max": 118.32388558510348, "mean": -1.518756463392258, "median": -1.7744670755604293, "min": -99.29154198096461}, "unigram": {"count": 14001, "max": 170.5717102443119, "mean": -3.119821117375229, "median": -2.9811596040509873, "min": -146.80228647527892}}`

## Diagnostic terms only

The following are diagnostic ranked evidence, not accepted lexicon terms:

### Contrast A positive diagnostic terms

| Term | Unit | Score | Docs first/second |
|---|---|---:|---:|
| `you` | unigram | 16.1977 | 22/31 |
| `'` | unigram | 9.4157 | 20/34 |
| `the` | unigram | 9.3445 | 39/80 |
| `>` | unigram | 9.1991 | 22/35 |
| `i` | unigram | 9.0317 | 28/38 |
| `- -` | bigram | 8.5886 | 7/43 |
| `"` | unigram | 7.8539 | 24/46 |
| `do` | unigram | 7.6006 | 20/40 |
| `you are` | bigram | 7.5425 | 14/6 |
| `image` | unigram | 7.3485 | 5/13 |

### Contrast B positive diagnostic terms

| Term | Unit | Score | Docs first/second |
|---|---|---:|---:|
| `'` | unigram | 170.5717 | 83162/1961 |
| `a` | unigram | 137.8591 | 110406/4742 |
| `"` | unigram | 137.3898 | 51373/1067 |
| `' s` | bigram | 118.3239 | 68777/1564 |
| `you` | unigram | 101.1618 | 83065/3006 |
| `this` | unigram | 92.5765 | 71643/3514 |
| `, i` | bigram | 69.1892 | 32517/938 |
| `where` | unigram | 68.0127 | 40016/1283 |
| `. "` | bigram | 64.8762 | 36892/552 |
| `i '` | bigram | 64.3195 | 23145/427 |

## Limitations and unexpected results

- The Step E fitting corpus is small and source-concentrated, especially for
  `teaches`; source-family provenance is retained and should be considered in
  I3 review.
- FineWeb 5k is a sampled background reference, not a complete model of benign
  web text.
- Prompt chunks can exceed one chunk per source document, so document and
  chunk frequencies are intentionally reported separately.
- Punctuation tokens are preserved for auditability and can appear as
  candidates; I3 must decide whether any are useful.
- Prompt and FineWeb records have no Step E human taxonomy labels; they are
  corpus roles, not ground truth.

No I3 acceptance/rejection rule or I4 review was implemented.
