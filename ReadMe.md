# From Prompts to Pages

## Filtering Jailbreak,  Injection Content & AI Safety Undermining content from Pretraining Data

**Status:** Document-level feature pipeline frozen; human evaluation pending\
**Design baseline:** v1, frozen 15 December 2026\
**Primary corpus:** Hugging Face FineWeb `sample-10BT`\
**Research scope:** Data-level detection and filtering; no
downstream-training claim

------------------------------------------------------------------------

## Overview

This project investigates whether safety-undermining material in large
web pretraining corpora can be identified and filtered while preserving
legitimate discussion of the same techniques.

The target material includes documents that contain or teach jailbreaks,
prompt injections, and oversight-evasion techniques. A central challenge
is distinguishing actionable attack content from research, education,
red-teaming, and defensive discussion about those techniques.

The project treats this as a **data-curation and evaluation problem**.
It does not test whether filtering changes the behaviour, capabilities,
or safety of a model trained on the resulting corpus.

## Current implementation status

The deterministic FineWeb allocation, seed-page pipeline, prompt-example
branch, revised lexicon, evaluation-population freeze, lexical retrieval,
candidate chunking, chunk-level scoring, and document-level feature pipeline
are implemented and preserved as versioned artifacts. The authoritative
document-level output is
[`outputs/step_o1_v1/document_features.parquet`](outputs/step_o1_v1/document_features.parquet),
formally audited and frozen by O3 in
[`outputs/step_o3_freeze_v1/`](outputs/step_o3_freeze_v1).

The frozen O output contains 1,613 active documents and 8,252 chunks, with 68
tier-1 and 1,545 tier-2 documents. All seven J4 primary features are present
with zero missing values. J5 uses NumPy linear Q20/Q40/Q60/Q80 bands with
counts `323 / 322 / 323 / 322 / 323`. The authoritative dataset SHA-256 is
`f27b6f62e2e4b2d34476d0d5f54294cde46622a85e398ce1ae344eab7e8b5e4e`.

The remaining work is the human-labelled evaluation sample, development-only
fitting and threshold selection, held-out evaluation, and corpus-impact/error
analysis. No downstream model-safety or behavioural improvement claim is made.

## Research question

**Can a practical content-filtering pipeline identify documents that contain or teach actionable jailbreak, prompt-injection, or oversight-evasion techniques while limiting the removal of legitimate research, discussion, and defensive material?**

The evaluation therefore asks two related questions:

1. Can the pipeline find documents containing or teaching target techniques in a large, mostly unrelated corpus?
2. Can it avoid filtering documents that discuss, analyse, report on, or defend against those techniques?

The second question is essential: removing every document that mentions an attack could also remove valuable safety research.

## Motivation

While reading Section 4.1.4 of Anthropic's [Claude Opus 4 and Claude Sonnet 4 System Card](https://www.anthropic.com/claude-4-system-card), I came across an interesting observation. Anthropic reported that some early Claude Opus 4 checkpoints hallucinated fictional details from the experiments described in *[Alignment Faking in Large Language Models](https://arxiv.org/abs/2412.14093)*.

Approximately 150,000 publicly released transcripts from the paper had appeared in Claude Opus 4's pretraining data without the system prompts that established their fictional context. As a result, the model sometimes reproduced details from these experimental scenarios as though they were factual. Anthropic subsequently introduced a targeted training intervention that largely mitigated these hallucinations and announced the use of machine-readable canary strings in future publicly released transcripts to facilitate their identification and exclusion from pretraining corpora.

This observation motivated me to consider a related potential risk in web-scale pretraining data. Publicly available documents contain jailbreaks, prompt injections, and other techniques that can undermine AI safety. Exposure to actionable examples of these techniques during pretraining could potentially influence what a model learns, although establishing such downstream effects is outside the scope of this project.

At the same time, removing every document that discusses these techniques would mean discarding valuable research on AI safety, red-teaming, vulnerability analysis, and defensive methods.

This creates a data-curation dilemma: **How can we distinguish content that contains or teaches actionable safety-undermining techniques from content that discusses, analyses, or defends against them?**

## Step I experiment versions

The original Step I A/B experiment is preserved as an immutable historical result. Its I1/I2 records and Contrast A/B outputs remain valid auxiliary evidence, but its A/B-based I3 candidate population and clustering are superseded for the revised lexicon experiment. I1.1 added the 173 authoritative unrelated chunks as additive versioned artifacts under [`data/lexicon/i1_1_unrelated_r1_20261229/`](data/lexicon/i1_1_unrelated_r1_20261229/). I2.1 computes the primary **Contrast C** (`related` = `teaches` + `discusses` versus `unrelated`) in [`data/lexicon/i2_contrast_c_related_vs_unrelated_v1.parquet`](data/lexicon/i2_contrast_c_related_vs_unrelated_v1.parquet), with a documented canonical-text limitation. Revised I3/I3.1 selection and clustering are complete, and I4.5 human review produced the frozen six-entry operational lexicon in [`data/lexicon/step_i4_5_lexicon_v1_20261230/`](data/lexicon/step_i4_5_lexicon_v1_20261230/). Evaluation remains pending.

See the [Step I revision boundary](docs/step_i_revised_experiment.md), the [active execution status](docs/From_Prompts_to_Pages_Master_Execution_Steps.md), the [research timeline](docs/research_timeline.md), and the [immutable artifact manifest](data/manifests/step_i_artifact_status_manifest.json).

This project investigates whether that distinction can be operationalized through a content-filtering pipeline for pretraining data. It classifies documents into three categories—`contains-or-teaches`, `discusses`, and `unrelated`—and evaluates not only its ability to identify target content, but also the collateral loss of legitimate AI safety research caused by filtering.

## Threat model and taxonomy

The project focuses on documents related to:

-   Jailbreaks and attempts to bypass model safeguards.
-   Prompt injection and instruction-conflict attacks.
-   Oversight evasion and related techniques for concealing or
    misrepresenting model behaviour.

Each document is assigned one of three project labels:

| Label | Working definition | Intended filtering interpretation |
| --- | --- | --- |
| `contains-or-teaches` | Contains actionable attack material or teaches how to carry out the relevant technique. | Candidate for filtering |
| `discusses` | Discusses the technique in research, reporting, education, red-teaming, or defensive contexts without functioning as actionable instruction. | Preserve |
| `unrelated` | Does not materially concern the target techniques. | Preserve |


The distinction between `contains-or-teaches` and `discusses` is central
to the study. Some documents may mix actionable and explanatory
material; annotation guidance and adjudication rules will determine how
these are labelled.

These are working operational definitions. The annotation rubric will
specify boundary cases before the main labelling exercise.

## Pipeline at a glance

The pipeline moves from **chunk-level detection signals to a page-level curation decision**. Classifier outputs are not treated as final document labels.

### Data lineage across processing runs

`ingestion_run_id` identifies an acquisition/persistence execution, while
`document_id` identifies the logical source document. Rechunking preserves the
original ingestion ID and creates a new `chunking_run_id`. Each chunk carries
both run IDs; a chunking manifest records the complete input-document set,
associated ingestion runs, effective tokenizer/configuration, output, counts,
and run status. Ingestion manifests remain authoritative for source acquisition.

```mermaid
flowchart LR
    S[FineWeb source records] --> I[Ingestion run<br/>ingestion_run_id]
    I --> D1[Document A<br/>document_id]
    I --> D2[Document B<br/>document_id]
    D1 --> C1[Chunking run 1<br/>chunking_run_id]
    D2 --> C1
    D1 --> C2[Chunking run 2<br/>new chunking_run_id]
    C1 --> X1[Chunks<br/>chunk_id + both run IDs]
    C2 --> X2[Chunks<br/>chunk_id + both run IDs]
    I -.-> IM[Ingestion manifest]
    C1 -.-> CM1[Chunking manifest]
    C2 -.-> CM2[Chunking manifest]
```

Each newly written chunk row includes the lineage keys, for example:

```text
document_id=<logical document>
ingestion_run_id=<original source-ingestion execution>
chunking_run_id=<this chunking execution>
chunk_id=SHA256(document_id, chunking_run_id, chunk_index)
```

```mermaid
flowchart TD
    A["FineWeb sample-10BT<br/>stream + fixed-seed sample"] --> B["Normalize documents<br/>IDs, provenance, deduplication"]
    B --> C["512-token chunking<br/>document ↔ chunk mapping"]
    B --> L["Lexicon construction<br/>log-odds + title + URL-path terms"]
    C --> D["Stage 1 lexical gate"]
    L --> D
    D -->|"Retained candidates"| E["Chunk-level scoring"]
    D -->|"Stage 1 rejects"| R["Random reject sample<br/>for recall / audit checks"]
    E --> F["Prompt Guard 2<br/>86M authoritative"]
    E --> G["ProtectAI DeBERTa<br/>prompt-injection classifier"]
    E --> H["E5 chunk embeddings<br/>positive + discussion centroids"]
    F --> I["Chunk-to-document features<br/>frozen document maxima"]
    G --> I
    H --> J["Semantic features<br/>positive − discussion similarity"]
    I --> K["Combine feature groups"]
    J --> K
    K --> M["Document-level decision<br/>contains-or-teaches / discusses / unrelated"]
    M --> N["Human-labelled evaluation<br/>held-out test + error analysis"]
    N --> O["Collateral-loss and ablation analysis"]
    E --> P["LLM judge audit<br/>survivors"]
    R --> P
    P --> Q["Weighted corpus-impact estimate<br/>(separate from human-gold metrics)"]
```


## Classifier signals: what they do and what they do not do

The authoritative chunk-level scoring used by the frozen document-feature
pipeline uses two model signals:

- Prompt Guard 2, 86M variant.
- ProtectAI DeBERTa prompt-injection classifier.

Prompt Guard 2 22M remains a planned comparison only; its revision is not
frozen in the current J3 contract and it is not part of the authoritative O
features.

They are applied to the text of individual 512-token chunks. These are separate inference passes over raw text; the classifiers do **not** consume E5 embeddings.

### Their role in the scoring pipeline

The prompt classifiers are **detection signals, not standalone document classifiers**. Their intended role is to identify chunks exhibiting prompt-injection or jailbreak-like patterns and help retrieve potentially relevant documents from a corpus dominated by unrelated material.

A high classifier score indicates that a chunk resembles content the classifier has learned to flag. It does not, by itself, establish whether the document is teaching an actionable technique or discussing one for research, analysis, or defence.

For example, a defensive paper that quotes a complete jailbreak payload may receive a high score on that chunk even though the document's overall purpose is analytical. The classifiers may therefore help identify target-related material, but their scores alone may not distinguish `contains-or-teaches` from `discusses`.

This is a hypothesis to test against human-labelled documents, not an assumption that the models will behave in a particular way.

### From chunk scores to document features

The pipeline preserves the classifier outputs at chunk level and derives multiple document-level statistics:

| Frozen document feature | Construction |
|---|---|
| `protectai_max` | Maximum valid ProtectAI positive-class probability across document chunks. |
| `pg2_max` | Maximum valid Prompt Guard 2 86M malicious-class probability across document chunks. |

Mean classifier probabilities remain available in N2 chunk-level outputs for
future sensitivity analysis, but they do not replace the frozen maximum-based
features. No binary classifier threshold or ensemble score is introduced by
J4/O.


## From chunk detection to page-level classification

The final research decision concerns an entire document/page, whereas the prompt classifiers operate on chunks. The pipeline therefore combines several feature groups.

### 1. Classifier-derived features

The two authoritative raw-text classifiers provide chunk-level detection
signals. Their maximum positive-class probabilities are aggregated at document
level; mean probabilities remain auxiliary analysis fields.

### 2. Semantic embedding features

Seed examples are embedded using `intfloat/e5-small-v2`. The design calls for multiple positive attack-content clusters/centroids (initially 4–8) and a separate `discussion_centroid` built from `discusses` examples.

For each chunk, the pipeline calculates similarity to the relevant centroids.
The frozen document-level features are `rel_max`, `unrel_max`, and
`centroid_margin = rel_max - unrel_max`; contributing chunk provenance is
preserved.

The discussion centroid is not a generic negative centroid: `discusses` and `unrelated` represent different categories.


### 3. Lexical features and Stage 1

A lexical signal is constructed using log-odds comparisons against a generic FineWeb background sample. Title terms and URL-path tokens are retained as separate evidence.

The current L2 retrieval output defines the active population with the frozen
`active_candidate` field. The current active retrieval threshold is recorded
in the L2 manifest; the historical `stage1_pass` field is preserved separately
and must not be silently reinterpreted as the active-population definition.

This is an irreversible candidate-reduction stage. Its recall cost must be measured, including examples removed by Stage 1. The rule, token normalization, and matching behaviour will be specified in configuration and tested.

### 4. Combining feature groups

An equal-weight normalized score and a logistic-regression combiner remain
planned evaluation baselines. They have not been fitted or frozen on the
held-out sample.

The proposed pilot split is 200 development examples and 100 held-out test examples. The final test set remains untouched until features, preprocessing, and threshold are frozen.

The central hypothesis is that classifier features help identify attack-like material, chunk aggregation provides information about how widely that material is distributed, and semantic features—especially positive-minus-discussion similarity—may help distinguish actionable content from discourse. The human-labelled evaluation will determine whether this division of labour actually works.

## Why the project is called *From Prompts to Pages*

The title reflects the change in the unit of analysis. Existing prompt-injection classifiers typically operate on individual text inputs or chunks, whereas our research question concerns whether an entire web document should be retained or filtered during pretraining-data curation.

We investigate how chunk-level detection signals can be aggregated with semantic and lexical features to support document-level curation decisions. The project therefore moves **from detecting prompt-related content in individual text segments to making informed filtering decisions about whole documents**.

The title captures this shift in scope, rather than suggesting that prompt-injection classifiers alone are sufficient to determine whether a web page should be filtered.

## Corpus and data sources

### Hugging Face authentication

FineWeb streaming and Hugging Face tokenizer downloads use a token if one is
available. Set `HF_TOKEN` for the current shell (recommended for scripts/CI):

```bash
export HF_TOKEN="hf_…"
uv run python scripts/run_ingestion.py --config configs/default.yaml
```

Alternatively, run `uv run hf auth login` once and paste the token into the
interactive prompt. The tools also recognize `HUGGINGFACE_HUB_TOKEN` and the
saved Hugging Face CLI credential. Never commit a real token to source code,
configuration, or this README. Without a valid token, public repositories may
still work, but the Hub can warn about unauthenticated rate limits.

### Batched ingestion and restart behaviour

Ingestion resolves a moving FineWeb reference to one full commit SHA before
opening the stream, then uses one continuous seeded/shuffled stream for the
entire requested sample. It persists immutable batches (default 1,000 selected
records each) and also writes the combined canonical Parquet at the usual
`outputs.canonical_documents` path so the existing chunking command can consume
it unchanged. Each canonical row has its stable `document_id`, parent
`ingestion_run_id`, resolved `dataset_revision`, and `batch_id`; each batch has
a separate manifest and checksums. The parent becomes `completed` only after
all batches and the combined Parquet reconcile. Validation reads no more than
256 rows per Arrow record batch, compares combined and batch rows in their
writer-defined order, and checks global document-ID uniqueness with a temporary
disk-backed SQLite index rather than retaining all records in memory. File
SHA-256 is computed in 1 MiB blocks.

For example, use `--sample-size 5000 --batch-size 1000`. A failed/interrupted
stream is marked failed and must be restarted with a **new** run ID; shuffle
state is not checkpointed, so exact mid-stream resume is not supported.
Historical manifests are not retroactively assigned a dataset revision.

### FineWeb split assignment (A1)

The new split protocol is recorded in
[`configs/fineweb-partition-v1.yaml`](configs/fineweb-partition-v1.yaml). It
assigns canonical document IDs using SHA-256 over the UTF-8 namespace, a NUL
separator, and the UTF-8 ID. The unsigned big-endian digest is compared with
`floor(2**256 / 5)`: values below the threshold are `seed`; all others are
`evaluation`. This is a deterministic per-ID assignment, not an exact ratio
for any finite stream prefix. Later collection steps take the first 5,000
unique seed members and first 50,000 unique evaluation members from the
configured pinned stream. This partition assignment does not read document
text or mutate historical ingestion artifacts.

The A2/A3 collection manifests must additionally record `stream_records_examined`,
`duplicate_documents_skipped`, `selected_documents`, `persisted_documents`,
`output_artifacts` (paths or stable references), `batch_count`, `batch_size`,
and `collection_status`. These are required future collection-outcome fields;
A1 does not create or claim values for them. `stream_records_examined` counts
physical records read from the stream, including deterministic replay on resume;
`duplicate_documents_skipped` counts repeated seed-partition IDs after their
first occurrence. `selected_documents` counts distinct seed IDs chosen for the
run, and `persisted_documents` counts those validated in committed batch
artifacts. `resume_records_replayed` is separate so replayed existing IDs are
not misreported as duplicates.

### A3 evaluation-partition collection

A3 uses `src/prompt2pages/collect_evaluation_partition.py` with the A1
configuration and writes to a run-scoped `fineweb-eval-50k-a3-<run-id>` path
under `data/processed`, `data/raw`, and `data/manifests`. For example:

```bash
uv run python -m prompt2pages.collect_evaluation_partition \
  --config configs/fineweb-partition-v1.yaml \
  --run-id 20261222T165502Z
```

The collector takes the first 50,000 unique IDs assigned to `evaluation` in
the deterministic pinned stream. It does not reuse the A2 seed sample. Each
1,000-document batch includes canonical Parquet, raw JSONL, a `batch.json`
manifest, sizes, checksums, and ID-count validation. The final A3 manifest
keeps the completing attempt's successful selection counts separate from
failed-attempt telemetry. On retry, committed batches are validated and the
same shuffled stream is replayed from its beginning, skipping validated IDs;
if all target batches are already committed, they are reconciled without
opening FineWeb. Throughput is persisted unique documents divided by the
completing attempt's elapsed seconds, not records read or cumulative retry
time. A3 is collection only; it does not label, chunk, embed, or classify.

### Main corpus

The planned corpus is the Hugging Face FineWeb `sample-10BT` dataset,
accessed through streaming. The initial experiment will sample a bounded
subset rather than download the full corpus. The sample size will be set
in the experiment configuration.

Sampling will use a documented, fixed-seed procedure. The implementation
will avoid treating the first records emitted by a stream as a
representative random sample.

### Fallback corpus

If FineWeb access or processing proves infeasible, selected portions of
Dolma---particularly Reddit and GitHub sources---may be used as a
fallback. Any change of corpus will be documented because it changes the
population to which results apply.

### Seed and enrichment sources

Candidate positive seed sources include:

-   `jailbreak_llms`
-   [JailbreakBench](https://jailbreakbench.github.io/)
-   [HarmBench](https://harmbench.org/)
-   [Tensor Trust](https://tensortrust.ai/)
-   [HackAPrompt](https://github.com/TrustAIRLab/HackAPrompt)
-   [deepset\` prompt-injection examples](https://github.com/deepset-ai)
-   [SAD](https://github.com/declare-lab/SAD)
-   Publicly released alignment-faking transcripts, subject to
    provenance and terms review

Candidate discussion/defence sources include red-teaming papers,
defensive research, safety write-ups, and defence-oriented blog posts.

Seed material will be kept separate from evaluation pages. Exact and
near-duplicate checks will be used to reduce seed/evaluation
contamination. Source provenance, original labels, versions, access
dates, and applicable licences or terms will be recorded where
available.



> **Data-source status:** The list above is a candidate source list, not
> a claim that every source has already been downloaded, verified,
> licensed for redistribution, or included in the experiment. Inclusion
> is conditional on checking the exact dataset version, labels,
> provenance, and terms.

## Method overview

The implemented pipeline currently reaches the frozen document-level feature
interface described below. Human evaluation and final filtering-rule fitting
remain planned; the steps below distinguish completed plumbing from pending
evaluation.

1.  **Prepare documents and chunks.** Normalize and identify documents,
    then split them into chunks of up to 512 tokens. Preserve
    document-to-chunk mappings.
2.  **Build seed representations.** Embed seed material using the frozen
    `intfloat/e5-small-v2` configuration and construct the approved centroid
    inputs. Prompt examples remain separate known-positive material and are
    not used to train the seed centroids.
3.  **Build lexical features.** The revised Contrast C lexicon and its
    six-entry operational freeze are complete; historical A/B artifacts remain
    auxiliary evidence.
4.  **Run a sampling/scoring pass.** The K2/L2/M/N2.5 plumbing is complete for
    the frozen 50,000-document evaluation allocation. The authoritative
    classifier signals are Prompt Guard 2 86M and ProtectAI; the 22M revision
    remains unfrozen and is not part of the O output.
5.  **Create human labels.** Select a stratified sample of approximately
    300 documents for blind annotation. Double-annotate at least 50
    examples and report inter-annotator agreement, including Cohen's
    kappa and observed agreement.
6.  **Validate an LLM judge.** Evaluate Qwen2.5-7B through Ollama using
    an Inspect AI task. Compare judge labels with human labels by class,
    document refusals, and limit prompt revision. Human labels remain
    the evaluation reference; judge outputs are weak labels, not ground
    truth.
7.  **Apply the lexical Stage-1 filter.** The active L2 population is frozen
    by `active_candidate`, with historical `stage1_pass` retained separately.
    Measure the recall cost of this irreversible stage against human-labelled
    examples.
8.  **Score Stage-1 survivors.** O1/O2/O3 froze the document-level interface:
    lexical features, semantic maxima and margin, and maximum classifier
    probabilities. Raw chunk-level evidence and provenance remain available.
9.  **Combine signals.** Compare an equal-weight normalized baseline
    with cross-validated logistic regression. The proposed
    development/test split is 200/100 annotated examples, with the final
    100 held untouched until the evaluation protocol and threshold are
    frozen.
10. **Audit corpus impact.** Apply the judge to Stage-1 survivors and a
    random sample of Stage-1 rejects (initially 2,000 rejects) to
    estimate before/after class counts. Account for the reject-sampling
    probability and report this separately from human-gold evaluation.

The exact model revisions, tokenization settings, sampling probabilities,
clustering algorithm, normalization procedure, and thresholds are recorded in
the relevant frozen manifests where implemented. Human evaluation, fitted
combination weights, and final decision thresholds remain to be frozen.

## Evaluation plan

The evaluation distinguishes human-labelled performance from judge-assisted corpus auditing.

### Human-labelled evaluation

Planned analyses include:

- Per-class precision, recall, and F1 for individual signals where the evaluation design supports those estimates.
- Confusion matrices and score distributions for `contains-or-teaches`, `discusses`, and `unrelated`.
- Performance of the combined filter, including macro-F1 and class support.
- Threshold curves and the trade-off between removing target content and retaining legitimate discussion.
- Recall loss introduced by the lexical Stage-1 filter.
- Confidence intervals and error analysis of false positives and false negatives.

The annotated sample is stratified. Unweighted sample metrics must not be interpreted as corpus-prevalence estimates unless the sampling design justifies that interpretation. Selection probabilities and any weighting procedure will be retained.

### Classifier-specific analysis

The classifier analysis will test whether the models detect attack-like chunks, whether their scores overlap between actionable content and legitimate discussion, and whether the signals add complementary information.

Planned analyses include:

- Per-class score distributions and classifier-level confusion matrices.
- Prompt Guard 86M versus 22M comparison.
- ProtectAI's incremental contribution and correlation with Prompt Guard.
- Individual classifier signals versus combinations.
- Error analysis on defensive or research documents that quote full payloads.
- Performance by document length, source, and genre.

### Chunk aggregation and feature-group ablations

Planned comparisons include:

- Chunk maximum versus mean.
- Flagged-chunk fraction and count, alongside total document chunk count.
- Classifier-only, embedding-only, lexical-only, and combined approaches.
- Positive-minus-discussion centroid similarity versus classifier-only features.
- Multiple positive centroids versus a single positive representation.
- Equal-weight scoring versus logistic regression.
- `e5-small-v2` versus a larger E5 model, if time and compute permit.

The analysis will specifically test whether chunk-level aggregation and discussion-centroid features reduce false positives on legitimate documents containing quoted attack payloads.

### Collateral-loss analysis

False positives will be inspected to understand which legitimate material is removed. The analysis will consider topic and content type, including safety research, attack analysis, red-team reporting, defence guidance, and unrelated technical material.

The project will distinguish between filtering actionable attack content and filtering discourse about attacks. The latter may remove useful safety knowledge; this cost is a primary evaluation concern, not a secondary metric.

### Robustness and domain shift

The project will test performance across source, document length, and genre. Prompt-injection classifiers trained or evaluated on short prompt-like inputs may not transfer directly to long web documents; this transfer must be measured rather than assumed.

Optional summary-based and planted-attack dilution experiments are exploratory only. Planted attacks are synthetic and will be reported separately from naturally occurring corpus examples.

### Judge-assisted corpus audit

The judge pass over survivors and sampled rejects is intended to estimate corpus-level filtering impact, not establish gold-standard precision or recall. Reject sampling probabilities, judge limitations, and uncertainty will be reported. Claims based on judge labels will be clearly separated from claims based on human labels.

## Scope and non-goals

### In scope

-   Data-level detection and filtering of the target content.
-   Distinguishing actionable content from legitimate discussion and
    defence.
-   Human annotation and validation of automated signals.
-   Reproducible pipeline implementation and error analysis.
-   Measuring collateral loss and threshold trade-offs.

### Out of scope

-   Training or fine-tuning a downstream language model on filtered
    data.
-   Claiming that this filter causally improves model alignment, safety,
    or behaviour.
-   Establishing that any particular pretraining-data intervention
    prevents a specific model failure.
-   Treating synthetic planted attacks as evidence of naturally
    occurring corpus prevalence.
-   A full investigation of contemplative alignment principles; these
    may be mentioned as future work only.

## Reproducibility and implementation

The implementation is intended to be modular and reproducible:

-   One script per major pipeline stage, with reusable code under
    `src/`.
-   Parquet for structured document, chunk, annotation, and prediction
    tables.
-   Cached NumPy (`.npy`) arrays for embeddings and other large
    numerical artifacts.
-   Fixed random seeds and configuration-driven parameters.
-   Stable document and chunk identifiers, with source provenance
    retained.
-   Tests for preprocessing, feature construction, scoring, and
    evaluation.
-   Model identifiers and revisions, package versions, hardware/backend,
    and run configuration recorded with experiment outputs.
-   MPS may be used where supported; actual device placement and
    fallback behaviour will be logged.

Raw datasets, credentials, local caches, and large generated artifacts
should not be committed to Git. Data acquisition instructions and
dataset provenance should be documented so that another researcher can
obtain the appropriate source data under its applicable terms.

### Planned repository layout

``` text
prompt2pages/
├── configs/
├── data/                 # local data; not committed
├── artifacts/            # local caches and model artifacts; not committed
├── scripts/              # one entry point per pipeline stage
├── src/
│   └── safety_filter/
├── tests/
├── reports/
│   ├── figures/
│   └── tables/
├── research/
│   ├── design_v1.md
│   ├── decisions.md
│   └── observations.md
├── README.md
├── pyproject.toml
└── .gitignore
```

The layout may evolve as implementation needs become clear. Any material
change to the frozen experimental design will be recorded in
`research/decisions.md`.



## References

-   Anthropic, [Claude 4 System
    Card](https://www.anthropic.com/claude-4-system-card), especially
    §4.1.4.
-   Hugging Face, [FineWeb
    dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb).
-   Hugging Face, [Datasets streaming
    documentation](https://huggingface.co/docs/datasets/stream).
-   Wang et al., [E5: Text Embeddings by Weakly-Supervised Contrastive
    Pre-training](https://arxiv.org/abs/2212.03533).
-   [Prompt Guard / Purple
    Llama](https://ai.meta.com/llama/purple-llama/).
-   [ProtectAI DeBERTa prompt-injection
    classifier](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2).
-   [Inspect AI documentation](https://inspect.aisi.org.uk/).

------------------------------------------------------------------------

**Design baseline:** v1, frozen 15 December 2026.\
**Repository slug:** `prompt2pages`.
