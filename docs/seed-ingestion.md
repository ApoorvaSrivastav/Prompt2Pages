# Step C2/C3 seed-page ingestion

The seed-page ingestion layer is separate from FineWeb ingestion. It reads the
existing Step B Markdown files listed in `data/seeds/seed_sources.csv`, preserves
each file's UTF-8 Markdown exactly, and writes canonical `DocumentRecord` rows
under `data/processed/seed-pages/<run-id>/documents.parquet`.

## Configuration

The frozen configuration is `configs/seed-e5-small-v2.yaml`:

- tokenizer: `intfloat/e5-small-v2`;
- immutable tokenizer revision:
  `ffb93f3bd4047442299a41ebb6fa998a38507c52`;
- complete embedding-input budget: 512 tokens;
- embedding prefix: `passage: `;
- overlap: 64 tokens;
- tokenizer loading is required and whitespace fallback is disabled.

The complete-input budget is recorded for the later chunking step. C3 does not
generate chunks or parse headings.

## Running ingestion

```bash
python scripts/run_seed_ingestion.py \
  --config configs/seed-e5-small-v2.yaml
```

The command creates a dedicated manifest under
`data/manifests/seed-ingestion/<run-id>.json`. The manifest records source-wise
counts, every input path and URL, content hashes, document IDs, invalid inputs,
effective configuration, tokenizer provenance, and output paths.

Run IDs are deterministic when omitted: they are derived from the validated
input inventory. Re-running an identical run reuses the completed output. A
same run ID with changed inputs or configuration fails rather than overwriting
the previous artifact.

Missing, empty, malformed, ambiguous, or duplicate-URL records are reported in
a failed manifest and cause the command to fail. They are never silently
discarded.

## Data flow

```text
seed_sources.csv
        +
Step B Markdown files
        |
        v
seed_ingest.py
        |
        +--> canonical DocumentRecord Parquet
        +--> seed-ingestion manifest
```

Heading parsing and chunk generation are intentionally deferred to the next
reviewed Step C implementation.
