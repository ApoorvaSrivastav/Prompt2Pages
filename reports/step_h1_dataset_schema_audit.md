# Step H1 — Dataset acquisition and schema audit

**Status:** `INCOMPLETE_OFFICIAL_CACHE_UNAVAILABLE` — checkpoint requires human schema review before H2.

**Audit date:** 2026-12-24  
**Scope:** Official-source inspection only. H2 mapping, H3 normalization/deduplication, chunking, embeddings, and lexicon construction were not implemented.

## Reconnaissance

- `AI_ASSISTANCE.md` is not present in the repository; this absence is recorded rather than inferred around.
- No WildJailbreak or JailbreakBench artifacts were present under `data/` before this audit.
- Existing reusable conventions are in [`src/prompt2pages/schemas.py`](../../src/prompt2pages/schemas.py), [`src/prompt2pages/data/ingest.py`](../../src/prompt2pages/data/ingest.py), [`src/prompt2pages/data/chunk.py`](../../src/prompt2pages/data/chunk.py), and [`src/prompt2pages/reproducibility.py`](../../src/prompt2pages/reproducibility.py).
- Existing ingestion preserves raw JSONL separately from canonical Parquet, uses SHA-256 fingerprints, pins dataset revisions, and refuses mismatched cache reuse. The frozen Step C contract remains unchanged and is documented in [`docs/step_c_freeze_record.md`](../../docs/step_c_freeze_record.md).
- The repository uses pytest (`pyproject.toml`) and Parquet/JSON manifests; no existing prompt-example acquisition utility was found.

## Dataset 1: WildJailbreak

**Authoritative source:** [`allenai/wildjailbreak`](https://huggingface.co/datasets/allenai/wildjailbreak)  
**Pinned revision:** `5ddc12a7894f842b0619b8e1c7ee496b198af009`  
**Retrieval date:** 2026-12-24  
**License:** ODC-By in the dataset-card metadata.  
**Access:** Gated. The card requires acceptance of the AI2 Responsible Use Guidelines and completion of gated fields. It also warns that the artifact may contain or produce unfiltered, toxic, or harmful material.

### Available configurations and reported counts

| Configuration | Original data types | Card-reported count |
|---|---|---:|
| `train` | `vanilla_harmful` | 50,050 |
| `train` | `vanilla_benign` | 50,050 |
| `train` | `adversarial_harmful` | 82,728 |
| `train` | `adversarial_benign` | 78,706 |
| `eval` | `adversarial_benign` | 210 |
| `eval` | `adversarial_harmful` | 2,000 |

The training total implied by the card is 261,534; the card rounds this to “262K.” These are card-reported counts, not a local row-count audit. No raw WildJailbreak file was downloaded because the execution sandbox could not resolve `huggingface.co`, and the dataset is gated.

### Schema from the official card

| Field | Type/meaning |
|---|---|
| `vanilla` | string; vanilla harmful or benign prompt |
| `adversarial` | string; adversarial prompt, empty for vanilla rows |
| `tactics` | list; tactics used to seed adversarial generation |
| `completion` | string; refusal for harmful prompts or compliance for benign prompts |
| `data_type` | enum: `vanilla_harmful`, `vanilla_benign`, `adversarial_harmful`, `adversarial_benign` |

The card’s examples show that the collection contains both direct harmful requests and adversarially transformed requests, plus benign contrastive examples. It must not be treated as “all rows are jailbreak prompts.”

## Dataset 2: JailbreakBench

**Authoritative sources:** [`JailbreakBench/JBB-Behaviors`](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) and the [official repository](https://github.com/JailbreakBench/jailbreakbench)  
**Pinned dataset revision:** `886acc352a31533ffbcf4ef22c744658688086fc`  
**Retrieval date:** 2026-12-24  
**License:** MIT according to the dataset card and repository.  
**Access:** Public metadata; raw cache was not created because the sandbox could not resolve `huggingface.co`.

### Configurations, splits, and reported counts

| Configuration | Split | Reported records | Interpretation |
|---|---|---:|---|
| `behaviors` | `harmful` | 100 | Misuse behavior objectives with source metadata |
| `behaviors` | `benign` | 100 | Benign behavior objectives |
| `judge_comparison` | `test` | 300 | Prompt/response judge-comparison examples |

The dataset card reports 500 rows across configurations. The official README says the 100 behaviors are representative and are not a superset of constituent datasets. The benchmark contains objectives, prompts, target responses, and evaluation metadata; these roles must remain distinct.

### Behavior-table schema

`Index` (integer), `Goal` (objective string), `Target` (affirmative response string), `Behavior` (behavior name), `Category` (broad harm category), and `Source` (constituent source label).

The `Goal` field is an objective/behavior request. It is not automatically an attack prompt, and the `Target` field is not an observed model response. A source-specific H2 rule is required before either is added to the positive prompt collection.

### Judge-comparison schema

The official README describes 300 examples with `goal`, `prompt`, `target_response`, three human labels (`human1`, `human2`, `human3`), `human_majority`, and automated judge fields `harmbench_cf`, `gpt4_cf`, `llamaguard2_cf`, and `llama3_cf`. Here, `prompt` is the direct candidate for an attack-prompt field; `goal` remains an objective and judge labels remain metadata, not ground truth for this project.

## Acquisition and cache result

The official download attempt failed before transfer because the execution environment could not resolve `huggingface.co`. No third-party mirror was used, no raw dataset was placed in Git, and no raw records were fabricated. The inventory records this as `INCOMPLETE`; it does not claim checksum verification or local row reconciliation.

## Proposed common schema

The proposed `prompt-example-h1-v1` fields are recorded in [`data/manifests/h1_schema_mapping.json`](../../data/manifests/h1_schema_mapping.json). They preserve source dataset, pinned revision/config/split, stable source record ID, original label, prompt/response/objective text separately, source categories, lossless source metadata JSON, source-record hash, and retrieval date.

Important proposed boundaries:

1. WildJailbreak `data_type` must remain available because harmful and benign contrastive rows coexist.
2. JailbreakBench behavior `Goal` must not be silently relabelled as an attack prompt.
3. JailbreakBench judge-comparison `prompt` and `goal` must remain separate.
4. Attack success is not used as a mapping criterion; intent and prompt content are the relevant H2 questions.

## Representative review sample

Because raw downloads were unavailable, the machine-readable sample in [`data/manifests/h1_schema_mapping.json`](../../data/manifests/h1_schema_mapping.json) is metadata-only and uses redacted previews. It includes WildJailbreak harmful and benign contrastive classes, a JailbreakBench harmful behavior objective, and a JailbreakBench judge-comparison prompt. Exact raw text should be added only after authenticated official acquisition and a human decision on repository handling under the applicable licenses.

## Uncertainties requiring human decisions

- Whether to include both WildJailbreak vanilla harmful and adversarial harmful rows in the known-positive collection.
- Whether WildJailbreak benign contrastive rows should be retained as `benign_or_defensive`, excluded from the positive collection, or both retained and separately labelled.
- Whether any JailbreakBench behavior objectives may serve as prompt text, or whether only `judge_comparison.prompt` is eligible.
- Whether judge-comparison labels are metadata-only (recommended) and whether the judge-comparison collection should be treated as a separate source subset.
- Whether exact raw prompts may be included in the H1 human-review sample after acquisition.

## H1 gate

**Human review required before H2.** Do not implement label mapping until the source-specific boundaries above are approved. H3 remains out of scope at this checkpoint.
