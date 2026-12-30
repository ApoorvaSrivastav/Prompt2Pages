# I4 provenance limitations

## Available provenance

- The revised I3 candidate table contains `term_id`, normalized term, term type, separate A/B/C evidence, support counts, and source-reference JSON fields.
- `source_examples` is non-empty for 2,179,249/2,195,038 revised I3 rows; `contrast_c_source_examples` is non-empty for 2,195,038/2,195,038 rows.
- The reference prefixes preserve contrast categories such as teaches, discusses, prompt, FineWeb, or unrelated, but they do not provide source-family metadata.
- I3.1 context records, when loaded by the existing code, include source category, source-document ID, chunk ID, canonical text, and original text hash. Those records could not be independently read in this environment; see the context verification report.
- Step E provenance preserves `source_family`, but `source_name` is unavailable for all 377 teaches/discusses fitting records, as recorded by the frozen project status.

## Quantified limitations

| Field or analysis | Availability | Consequence |
|---|---|---|
| Source-family field in revised I3 candidates | 0/2,195,038 | No candidate-level source-family distribution can be computed |
| Source-category reference JSON | Available where recorded | Category prefixes cannot substitute for source family |
| Parent-document IDs in revised I3 candidates | Not present; only support counts | Parent-document concentration cannot be independently recomputed from I3 alone |
| Context source-document IDs | Present in the I3.1 loader contract, not independently read | Hash and document-lineage audit remains blocked |
| Step E `source_name` | 0/377 available | Source-name concentration is unavailable |

Do not infer GitHub/LessWrong/arXiv or any other source-family label from a reference prefix. Source-concentration analysis is therefore limited to the documented upstream source-family summaries and cannot be extended to the duplicate populations from the revised I3 table alone.
