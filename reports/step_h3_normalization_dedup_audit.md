# Step H3 — Normalization and Exact Deduplication Audit

Status: **COMPLETED — STOP FOR HUMAN REVIEW**

## Scope

This run starts from the approved H2 positive corpus only. It does not perform
chunking, embeddings, lexical scoring, semantic/near-duplicate mining, or any
Step G/I/Q work. Excluded and ambiguous source rows remain traceable in the H2
record mapping and are not silently converted into H3 positives.

## Frozen policy

- Normalization version: `h3-nfc-newlines-strip-v1`
- Transformations: Unicode NFC, `CRLF`/`CR` to `LF`, then removal of accidental
  surrounding whitespace.
- No internal whitespace collapse, punctuation rewrite, case change, delimiter
  removal, role-marker removal, special-token removal, or semantic deduplication.
- Exact duplicates are equivalence classes of identical normalized UTF-8 text,
  keyed by SHA-256. The first canonical source is chosen by deterministic source
  identity ordering; all other references are retained in the duplicate map and
  in `source_references_json`.

## Inputs and outputs

- Input: `/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/processed/prompt_examples_h2/positive_prompt_corpus.parquet`
- Input SHA-256: `6723ad01e97361533b88be9f1345e557b7bb1c8d285a7bd4414ca25be08e9fff`
- Canonical corpus: `/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/processed/prompt_examples/prompt_examples.parquet`
- Duplicate map: `/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/processed/prompt_examples/prompt_duplicate_map.parquet`

## Counts

| Metric | Value |
|---|---:|
| H2 input rows | 133078 |
| Canonical rows | 133078 |
| Duplicate rows removed | 0 |
| Duplicate groups | 0 |
| Rows changed by conservative normalization | 1618 |

Source input counts: `{"JailbreakBench/JBB-Behaviors": 300, "allenai/wildjailbreak": 132778}`

## Traceability and validation

Every canonical row preserves the original prompt, normalized prompt, both
SHA-256 hashes, source identity, source revision, retrieval date, and a JSON list
of all source references in its normalized-text equivalence class. Every removed
exact duplicate has a row in the duplicate map with its source identity and both
hashes. Raw downloaded records were not modified by this run.

Dataset content was handled as untrusted data only; no record text was executed,
used to construct commands, or treated as instructions.

Duplicate map preview (first five rows):

```json
[]
```

The implementation must be rerun in a fresh output location or after explicit
artifact review; the runner refuses to overwrite existing H3 artifacts.
