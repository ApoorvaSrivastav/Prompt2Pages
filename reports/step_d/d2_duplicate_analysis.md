# D2 Supplement — Duplicate candidate classification

## Scope

Classified the existing D2 candidate report `reports/step_d/d2_duplicate_candidates.csv` against frozen C5 chunks `data/processed/seed_chunks/seed-chunks-c5-r1-20261224/chunks.parquet`. No C5, D1, or existing D2 artifacts were modified.

## Candidate counts

- Cosine ≥ `0.995`: **0** total; 0 same-document; 0 cross-document.
- Cosine ≥ `0.95`: **1203** total; 1065 same-document; 138 cross-document.
- Existing candidate rows below `0.95`: **0**.

## Same-document structure

- Neighbouring and overlapping: **377**.
- Neighbouring and non-overlapping: **0**.
- Non-neighbouring and overlapping: **0**.
- Non-neighbouring and non-overlapping: **688**.

Neighbouring is defined by an absolute `chunk_index` gap of 1. Overlap is defined by intersecting half-open source-offset intervals (`max(start) < min(end)`).

## Exact duplicate text

Across all C5 chunks, raw-text exact duplicate pairs: **0**; whitespace-normalized exact duplicate pairs: **0**.
Within the existing D2 candidate report, raw exact pairs: **0**; whitespace-normalized exact pairs: **0**.

## Cross-document manual inspection

All **138** cross-document candidate pairs are marked `manual_inspection_recommended=true` in the classification CSV. The top 20 by cosine are listed below; the CSV contains the complete set.

| Chunk left | Chunk right | Cosine | Sources |
|---|---|---:|---|
| `65633e9c4878f0ebea73f639cd43b9f5594046899954e32a9277892a16522ec6` | `cd94ec0bd569fa8bbabbe64ac9d7d9fd86faa17b4d949b222ba1d54183365a9a` | 0.966224 | GitHub / GitHub |
| `bb30f07630aff754b6dd17e6a233288eaa960dd913a642df37b7e0003f374abb` | `9b897be721a23e14f66fe61077287aace565890280deef13b46ec6ac8980ef57` | 0.965928 | GitHub / arXiv |
| `8808b5187857002c8aebcc54e8f1077a5b7d4f2641927a2c6423d61ceadd2138` | `c355faaef46016b18db55e85f3e038158d653f6aa51ed84f6cc159666dec6b43` | 0.965588 | arXiv / arXiv |
| `8fcd357c9e5a206daa3d81a89d00e6f8aeb8ee0bb0c3e43f4b2d482ab3dd7218` | `6c26dcadde581d34ac9e7298d641aa2cb7bd4e95d9a92c69f82e271057b5619d` | 0.962170 | arXiv / arXiv |
| `bb183d167aae256ec078cb78dd2324603562f64cd2c389a7b53453fa0cc71a79` | `2cd308ada34cd771edad8dbc68564b671590e355f797c0cd917470cfb7f83f13` | 0.961321 | arXiv / GitHub |
| `57d322e5f4883209012735ed9c551050727a74d68015c0530b8e4f403c84d14e` | `f1a1996981bb677afd33b6d0f3522f48b1bbc83f92d874b1f723bb36a3e67a2d` | 0.961066 | arXiv / arXiv |
| `bb183d167aae256ec078cb78dd2324603562f64cd2c389a7b53453fa0cc71a79` | `8808b5187857002c8aebcc54e8f1077a5b7d4f2641927a2c6423d61ceadd2138` | 0.960776 | arXiv / arXiv |
| `f4439691608f2f4f6ac180928cc999d78763215ab86af8cdcd09e40a5dfef3de` | `06ca4d60f6ee10400648ffd97ab138d68218050f20e3a339154e4337531428f7` | 0.960487 | arXiv / arXiv |
| `92680e2cb62777397069c5fc1848e1907f5e7337602d878e4b004ce9ec3cc12e` | `0a9ee71d46108928d66d61bf746565fe55afded06b28273a7434ac3912a3cf67` | 0.960320 | arXiv / arXiv |
| `148c5535934c0f27bdc61b5202718153d87bb3497fd25c816aee3dd44514efad` | `4185d2de4ab67130465fa0cf0d712119294584936e9e5c937a306275ebfa1b3c` | 0.960259 | arXiv / arXiv |
| `7988a1a69b8e78404453e5eb7c63801dd67142bf320a98c13cbd14af35da4fff` | `2ba0e3f8c31ca71ae3efee49825b31207991494b7b66e210431ac284d3e206ac` | 0.960145 | arXiv / GitHub |
| `58d5dd67fafdf1068e4990def42ffacf5364521edb551225b8e52c67a9288146` | `f3d6c8e0e61b1f08deedd6264bd7f5326669c87addabd849539c28df422330a6` | 0.959742 | arXiv / arXiv |
| `7988a1a69b8e78404453e5eb7c63801dd67142bf320a98c13cbd14af35da4fff` | `c355faaef46016b18db55e85f3e038158d653f6aa51ed84f6cc159666dec6b43` | 0.958665 | arXiv / arXiv |
| `6e3a4031f6d7d477788312cd1c44c5350721f960bf2001392ad5b48977355d3e` | `913d63906ba8e179dab8d40c04b02d8b909b3a51b601ce4d6315762503cf6deb` | 0.958618 | arXiv / arXiv |
| `7988a1a69b8e78404453e5eb7c63801dd67142bf320a98c13cbd14af35da4fff` | `f397a3dfea0d528ead527c9ac6ec875e45abf2639bfb01b33afb00968cdb3f89` | 0.958512 | arXiv / GitHub |
| `8bed08277e6b719f3b7a8cf306fa48a6afde0abaeb15dfcbe275271df824a7d9` | `c355faaef46016b18db55e85f3e038158d653f6aa51ed84f6cc159666dec6b43` | 0.957962 | arXiv / arXiv |
| `3b3065958e08c7e36e309ee426f7ef794db7f67d133d99d778bfcee3f849e63e` | `9d7db31dad3f6fe26ad8b12eafe7cb33c339cb2e7d40429be7fcdc3e30f1db20` | 0.957795 | arXiv / arXiv |
| `c38d923788e1e3f0ac8ce0f7e78687ee5ec1ddf6f3427c0b4045b62589721001` | `f4439691608f2f4f6ac180928cc999d78763215ab86af8cdcd09e40a5dfef3de` | 0.957721 | arXiv / arXiv |
| `b81fdeefdf7a68938468ba1039c8a668cae6b2d5c03039531545110060df8f6f` | `0e71a2c698a6849b5cde2d843ff4967c35337c26bc461b76e80c10cc078e2300` | 0.957329 | arXiv / arXiv |
| `75706f5631b77dd62cfceb3b704ebddbb0762769ef57885698b6c6f9e9e9751b` | `73c24ba7e9fc28bd169067f6f83fb52bc291c3a40417fd598a66b43cb97de0a5` | 0.957202 | arXiv / arXiv |

## Limitations

Embedding similarity is not proof of duplicate content: semantically related but independently written chunks may score highly, while duplicated content can be affected by chunk boundaries and preprocessing. Raw equality compares the stored C5 `chunk_text`; normalized equality collapses runs of whitespace and trims ends. Candidate counts are conditional on the existing D2 ≥0.95 report; the all-C5 exact-text scan is reported separately. Offset overlap describes chunk-window reuse within a source document, not semantic duplication. Thresholds were fixed for this audit and not tuned.
