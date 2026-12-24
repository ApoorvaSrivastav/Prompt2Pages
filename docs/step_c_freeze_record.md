# Step C Freeze Record — Seed Ingestion and Chunking

**Freeze date:** 2026-12-24  
**Status:** FROZEN WITH DOCUMENTED MINOR LIMITATIONS  
**Scope:** C2 configuration, C3 seed ingestion, C4 heading metadata, C5 seed chunking, and C6 quality audit

## Frozen runs and artifacts

| Stage | Run ID | Artifact | Manifest |
|---|---|---|---|
| C3 parent ingestion | `seed-pages-c3-r1-20261224` | [`documents.parquet`](../data/processed/seed-pages/seed-pages-c3-r1-20261224/documents.parquet) | [`seed-pages-c3-r1-20261224.json`](../data/manifests/seed-ingestion/seed-pages-c3-r1-20261224.json) |
| C5 seed chunking | `seed-chunks-c5-r1-20261224` | [`chunks.parquet`](../data/processed/seed_chunks/seed-chunks-c5-r1-20261224/chunks.parquet) | [`seed-chunks-c5-r1-20261224.json`](../data/manifests/seed-chunking/seed-chunks-c5-r1-20261224.json) |

The frozen configuration is [`configs/seed-e5-small-v2.yaml`](../configs/seed-e5-small-v2.yaml). SHA-256 checksums for the frozen Parquet artifacts, manifests, and configuration are recorded in [`step_c_checksums.sha256`](step_c_checksums.sha256).

## Counts and source distribution

### C3 parent documents

- Total: **102**
- GitHub: **30**
- LessWrong: **40**
- arXiv: **32**

### C5 chunks

- Total: **2,606**
- GitHub: **395**
- LessWrong: **596**
- arXiv: **1,615**

Manifest counts match the persisted Parquet rows. The C3 and C5 manifests both
report `status: completed`, and their output references resolve to the artifacts
listed above.

## Frozen tokenizer and chunking contract

- Tokenizer: `intfloat/e5-small-v2`
- Immutable tokenizer revision: `ffb93f3bd4047442299a41ebb6fa998a38507c52`
- Complete encoded input limit: **512 tokens**, including prefix and special tokens
- Embedding prefix: `passage: `
- Overlap: **64 source/content tokens**
- Prefix and special tokens are excluded from stored `chunk_text`
- Stored `token_count` means source/content tokens only
- No tokenizer fallback is permitted
- Original Markdown substrings and character offsets are preserved
- Heading boundaries are metadata only; chunks are not forced to split at headings

## Validation evidence

- C3 document count: **102**; manifest/Parquet reconciliation: **PASS**.
- C5 chunk count: **2,606**; manifest/Parquet reconciliation: **PASS**.
- C5 source counts match Parquet: **PASS**.
- C5 tokenizer revision and frozen configuration: **PASS**.
- C5 validation errors: **none**.
- Maximum complete encoded input: **512 tokens**.
- Full test suite: **131 passed in 5.27s**.

C6 quality audit: [`reports/step_c/c6_seed_chunk_audit.md`](../reports/step_c/c6_seed_chunk_audit.md)

- Audited chunks: **15** using fixed seed `20261224`.
- `PASS`: **6**.
- `MINOR_ISSUE`: **9**.
- `MAJOR_ISSUE`: **0**.
- `UNUSABLE`: **0**.
- No content-loss, offset, heading-metadata, or token-budget errors were found.

## Known minor limitations

The C6 audit documents expected tokenizer-boundary context fragmentation,
occasional Markdown table/HTML boundary fragments, and arXiv PDF extraction
artefacts such as page-label headings, hyphenation, and column interleaving.
These are preserved source artefacts or boundary limitations; no corrective
regeneration is recommended from the completed audit.

## Freeze policy

1. Do not edit frozen source Markdown, C3 parent records, C3 manifests, C5 chunks,
   or C5 manifests in place.
2. Step D must consume the C5 chunks read-only.
3. Any correction or configuration change requires a new run ID and a new
   manifest; the existing artifacts and audit records must be preserved.
4. Record the relevant configuration, tokenizer revision, code changes, input
   identities, output hashes, and validation evidence for every new run.
5. Do not reinterpret C6 quality labels as semantic `teaches`, `discusses`, or
   `unrelated` labels.

Step C is frozen for review. Step D has not been implemented or executed.
