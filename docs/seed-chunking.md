# Step C4/C5 seed heading metadata and E5 chunking

The seed chunking path reads the canonical parent records from the completed C3
run and never rewrites the Markdown source or parent text. It extracts heading
metadata first, then reuses the existing `chunk_document()` implementation for
token-offset chunk construction.

## Heading policy

`markdown_headings.py` recognizes ATX headings (`#` through `######`) and Setext
headings. Heading-like lines inside fenced backtick or tilde blocks are ignored.
Leading YAML-like frontmatter is preserved and excluded from heading detection.
Each heading records its original source offsets, level, parent heading, order,
and hierarchical section path. Chunk metadata includes the active heading plus
all heading records represented by the chunk, so crossing a heading boundary is
not misreported as belonging only to the starting section.

The parser does not normalize Markdown, remove syntax, or force chunk boundaries.
Unsupported Markdown constructs remain in the source text and are not silently
discarded.

## Complete-input budget and overlap

For each source-token window, the chunker evaluates the actual encoded model
input:

```text
passage: {original_source_substring}
```

with tokenizer-added special tokens. If it exceeds 512 tokens, the candidate
window is reduced until the actual encoded input is within the limit. The stored
`chunk_text` is only the original source substring; the prefix and special tokens
are not stored. `token_count` is the number of source tokens in that substring,
excluding the prefix and special tokens.

Overlap is measured in source-token positions. Consecutive windows share 64
source tokens whenever another full window follows. The final window is allowed
to be shorter because no later window exists.

## Outputs

```bash
python scripts/run_seed_chunking.py \
  --config configs/seed-e5-small-v2.yaml \
  --run-id <new-run-id>
```

Outputs are written to `data/processed/seed_chunks/<run-id>/chunks.parquet` and
`data/manifests/seed-chunking/<run-id>.json`. The manifest records parent and
ingestion-manifest hashes, tokenizer provenance, configuration hash, counts,
validation results, and output artifact hash. A matching completed run is reused;
changed configuration or incomplete artifacts cause a refusal rather than an
overwrite.
