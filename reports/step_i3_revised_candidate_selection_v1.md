# Step I3 — Revised C-primary Candidate Classification

**Status: REVIEW PRIORITIZATION ONLY — HUMAN REVIEW REQUIRED**

This run preserves the frozen Contrast C table and all A/B/C evidence. It adds deterministic C-primary review tags; it does not select lexicon entries, modify historical I1/I2/I3 artifacts, tune a threshold, or use evaluation data.

- Contrast C input SHA-256: `92231780e04dee6dfa4f0a811f71a5336db944fa3a69f6f48716790e1e466c71`
- Candidates classified: **2195038**
- Unique candidate keys: **2195038**
- Duplicate candidate keys: **0**

## Classification policy

Contrast C is primary. A and B are independent auxiliary tags using the existing support rules. Positive score means `score > 0` among rows with sufficient support; no new numeric cutoff is introduced and scores are never combined.

| Revised group | Count |
|---|---:|
| AMBIGUOUS_OR_CONFLICTING | 2330 |
| A_ONLY | 511 |
| B_ONLY | 22720 |
| C_A_B_SUPPORTED | 411 |
| C_A_SUPPORTED | 513 |
| C_B_SUPPORTED | 317 |
| C_SUPPORTED | 392 |
| LOW_SUPPORT | 2165770 |
| NEGATIVE_OR_NON_DISCRIMINATIVE | 2074 |

## Outputs

- Review Parquet SHA-256: `3918eb17e4b91df841a96c8c2d8ff709e200eeed0a48392cc2932c9d09127ac4`
- Review CSV SHA-256: `bdc41cf394ec4609f1f7f88357502e5edfbb76784e34d725ebd872af374259ae`
- Config copy SHA-256: `520eac0de537df58b06d03436bed7e6642012bd61e11e436b68eeb3d7b640224`

## Limitations

- These groups prioritize review; they are not human labels or lexicon inclusion decisions.
- Contrast C is estimated from 377 related chunks and 173 unrelated chunks across the recorded parent-document supports; it is not a corpus-prevalence estimate.
- Prompt concentration, missing Step E `source_name`, and the canonical-C5 text reconciliation limitation remain inherited from I2.1.
- Revised I3.1 clustering is complete and separately verified. I4 human review
  remains pending; the technical context-integrity blocker was cleared by the
  2026-12-30 remediation closure, but sampling methodology approval and sample
  generation have not started.

## Stop condition

The revised I3 table is complete. No lexicon was frozen and no downstream filtering or evaluation was run.
