# FineWeb schema observation

Inspected 5 streamed records from `HuggingFaceFW/fineweb`, configuration `sample-10BT` (2026-12-17). All five records exposed the following fields; no fields were missing or null in this sample, all texts were non-empty, and all five language values were `en`.

| Field | Observed type | Example / note |
| --- | --- | --- |
| `id` | `str` | UUID-like URN, e.g. `<urn:uuid:39147604-bfbe-4ed5-b19c-54105f8ae8a7>` |
| `text` | `str` | Document content; preview limited to 1,000 characters by inspector |
| `dump` | `str` | `CC-MAIN-2013-20` |
| `url` | `str` | Source URL |
| `date` | `str` | ISO timestamp, e.g. `2013-05-18T05:48:59Z` |
| `file_path` | `str` | Common Crawl S3 WARC path |
| `language` | `str` | `en` in all five sample records |
| `language_score` | `float` | Scores observed between 0.8232 and 0.9738 |
| `token_count` | `int` | Source token counts observed: 142, 703, 576, 575, 708 |

Observed text character lengths: 414, 3018, 2825, 2467, 3303. This is a small streaming sample, not a guarantee that all records have every field. The mapping preserves unrecognized fields in canonical metadata, and ingestion writes full raw source records separately as JSONL.

## Representative record mapping

For the first observed record, the source ID is `<urn:uuid:39147604-bfbe-4ed5-b19c-54105f8ae8a7>`, source token count is `142`, language is `en`, and its text has 414 characters. The canonical record retains these source fields and original text, computes SHA-256 over the text, and computes `document_id` deterministically from dataset, configuration, and source ID. The actual document identifier/hash are generated in the ingestion pilot manifest/data artifacts, which are excluded from Git.
