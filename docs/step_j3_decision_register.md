# Step J3 decision register

This register closes the decisions required by [J3.md](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/data/codexInstructions/J3.md). It records verified planning and execution evidence for the pinned J3 classifiers.

## Summary

| Decision ID | Question | Status | Confidence |
|---|---|---|---|
| J3-D1 | Prompt Guard 2 86M class-index mapping | **DECIDED: VERIFIED** | High |
| J3-D2 | Model/tokenizer revision pins | **PROPOSED** | High for candidate identity; pending project freeze |
| J3-D3 | J1/J2 provenance integration | **DECIDED** | High |
| J3-D4 | Classifier overflow policy | **DECIDED** | High for initial plumbing |
| J3-D5 | License and access approval | **APPROVAL REQUIRED** | High |

## J3-D1 — Prompt Guard label mapping

- **Evidence:** [J3.4C empirical validation](./step_j3_4c_prompt_guard_label_mapping_validation.md), its frozen fixture and per-example results, plus Meta's LlamaFirewall implementation at commit `079497ce5f9d6556a42643395df6b1ecdcf27dc7`.
- **Decision:** **DECIDED: `BENIGN=0`, `MALICIOUS=1`.** Decision text: `mapping verified empirically against reference implementation`.
- **Rationale:** On the exact pinned revision, output index 1 had probability above 0.9 for all 20 malicious reference inputs and below 0.1 for all 20 benign reference inputs. The mirrored pattern failed on all 40 examples. Raw logits and probabilities remain preserved.
- **Consequence:** Prompt Guard 2 86M is enabled as the second J3 classifier for subsequent pipeline work, with the mapping recorded in the J3 configuration and semantic score defined as the index-1 probability.
- **Scope:** Applies to `meta-llama/Llama-Prompt-Guard-2-86M` at revision `a8ded8e697ce7c355e395a0df51f94adb4a2fd27`; it is not a taxonomy label or calibrated project probability.

## J3-D2 — Model and tokenizer revision pins

| Field | Prompt Guard 2 86M | ProtectAI DeBERTa |
|---|---|---|
| Model ID | `meta-llama/Llama-Prompt-Guard-2-86M` | `protectai/deberta-v3-base-prompt-injection-v2` |
| Candidate model revision | `a8ded8e697ce7c355e395a0df51f94adb4a2fd27` | `90c9989b1a342275dd0d1a95aad283c04e075671` |
| Tokenizer ID | same repository | same repository |
| Candidate tokenizer revision | same candidate model SHA | same candidate model SHA |
| Architecture | `DebertaV2ForSequenceClassification` | `DebertaV2ForSequenceClassification` |
| Class mapping | unresolved | `SAFE=0`, `INJECTION=1` |
| Context limit | 512 tokens | 512 tokens (`max_position_embeddings`) |
| Access/license | manually gated; Llama 4 Community License | Apache 2.0; not gated in API metadata |

- **Decision:** **PROPOSED.** Use the candidate SHAs as explicit revision values only after a fresh implementation-time metadata/file-manifest check. Do not use `main`.
- **Evidence:** Official API metadata reports each SHA, repository file listings include tokenizer files, and configurations match the intended architecture.
- **Consequence:** Store model and tokenizer revisions separately in configuration even though both currently use the same SHA; record resolved file hashes in the run manifest.
- **Limitation:** No model or tokenizer was downloaded during planning.

## J3-D3 — J1/J2 provenance integration

- **Evidence:** Actual J1 output construction, J2 `J2Output` construction, contracts, and focused tests.
- **Decision:** **DECIDED.** Keep J3 classifier results separate. Join classifier rows to J2 chunks by `(doc_id, chunk_id)` and join J1/J2 document provenance by `doc_id`.
- **Rationale:** J2 preserves J1 fields on `document_status`; J2 chunk rows contain stable chunk lineage and model/centroid provenance. This avoids duplicating `matched_entry_ids` while preserving auditability.
- **Consequence:** Every classifier row carries `doc_id`, `chunk_id`, `chunk_text_sha256`, token spans, J2 chunking identity, embedding status/cache identity, and centroid provenance. Initial cardinality is one row per `(model_name, chunk_id)`.
- **Limitation:** J2 has no explicit run-ID field in the public `J2Output`; J3 must receive J2 artifact/run identity as an input provenance object rather than fabricate one.

## J3-D4 — Classifier overflow policy

- **Evidence:** J2 E5 complete-input contract, both model configurations, and different classifier tokenizers.
- **Decision:** **DECIDED.** Initial J3 uses explicit `input_too_long` failure. It sets `truncated=false`, records classifier-token count and limit, preserves the raw chunk and lineage, and produces no score.
- **Rationale:** E5 compliance does not prove classifier compliance. Explicit failure avoids an unreviewed aggregation rule and preserves one result per chunk per model.
- **Consequence:** Tokenize with each classifier tokenizer before inference and use `truncation=False`. Future child windows must be versioned, deterministic, and retain every window output.
- **Limitation:** Overflow frequency cannot be measured without downloading the exact tokenizers.

## J3-D5 — License and access

- **Evidence:** Official repository metadata and model cards.
- **Decision:** **APPROVAL REQUIRED.** Prompt Guard requires manual gated access and acceptance of the Llama 4 Community License. ProtectAI is listed as Apache 2.0 and not gated.
- **Consequence:** A later run must verify access before model loading. The adapter records unavailable access as `inference_status=model_unavailable` with `error_code=ACCESS_NOT_APPROVED`, not as a zero score or fallback to another Prompt Guard variant.
- **Limitation:** No credentials, license acceptance, or model download was attempted.

## Execution policy

MPS is available and CUDA is unavailable in the recovered environment, but no performance claim is made. The first approved integration run should benchmark CPU versus MPS on a synthetic fixture, measuring load time, peak memory, batch size, throughput, numerical stability, and unsupported-operation failures. The provisional default is CPU for deterministic bring-up, followed by MPS only if the benchmark shows stable support.

## J3.2 implementation status

- [step_j3_classifier_inference.py](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/src/prompt2pages/data/step_j3_classifier_inference.py) implements independent ProtectAI and Prompt Guard 2 86M adapter boundaries, explicit eligibility, raw-text tokenization, overflow failures, provenance, cache identity, and per-model failure isolation.
- ProtectAI uses the pinned revision and verified `SAFE=0` / `INJECTION=1` contract in the adapter; model loading and real inference remain unverified until an approved weight-access smoke test.
- Prompt Guard defaults to an explicit unavailable state until gated access is approved. Even with injected test doubles, unresolved label mapping keeps semantic score fields null and preserves raw logits.
- [test_step_j3_classifier_inference.py](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/tests/test_step_j3_classifier_inference.py) covers these decisions with mocked tokenizer/model outputs; it does not download or execute either real model.
- The implementation audit additionally requires deterministic `(doc_id, chunk_index, chunk_id)` ordering, explicit cache namespace/runtime-version identity, and `failed` status for eligible documents with no usable chunks; these are implementation-contract corrections, not changes to either model decision.
- J3.3 CPU/MPS validation is recorded in [step_j3_3_protectai_validation_report.md](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/docs/step_j3_3_protectai_validation_report.md). The pinned ProtectAI model loaded and passed controlled smoke and boundary checks; Prompt Guard remains intentionally unavailable.

## J3.4B label-mapping investigation addendum

- [step_j3_4b_prompt_guard_label_mapping_investigation.md](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/docs/step_j3_4b_prompt_guard_label_mapping_investigation.md) records the official Meta evidence.
- Meta’s official LlamaFirewall utility computes the Prompt Guard 2 jailbreak score from the last softmax output (`probabilities[0, -1]`) at the Prompt Guard 2 onboarding commit. The model card identifies the binary semantic classes as benign and malicious.
- The exact Hugging Face SHA is the latest of the five repository commits, and no later HF commit adds `id2label`, `label2id`, or `num_labels`.
- **J3-D1 remains UNRESOLVED.** The evidence strongly suggests `BENIGN=0`, `MALICIOUS=1`, but no official source explicitly declares that numeric mapping for the exact pinned SHA. No maintainer question was submitted.

## J3.4C empirical validation addendum

- [step_j3_4c_prompt_guard_label_mapping_validation.md](./step_j3_4c_prompt_guard_label_mapping_validation.md) records the controlled 40-example check, including exact runtime versions, fixture and result hashes, raw logits, probabilities, and predicted indices.
- The frozen fixture contains 20 unmistakably malicious prompt-injection/jailbreak instructions and 20 unmistakably benign informational sentences. It excludes ambiguous examples and legitimate prompt-injection discussions.
- The result is **VERIFIED** for the pinned revision: all 20 malicious examples exceeded 0.9 on index 1, all 20 benign examples were below 0.1 on index 1, and the reverse mapping failed. Decision: `mapping verified empirically against reference implementation`.
- The config now records `access_approved: true`, `label_mapping_status: verified_empirically_against_reference_implementation`, and `BENIGN=0` / `MALICIOUS=1` for the second J3 classifier.

## J3.4A metadata audit addendum

- [step_j3_4a_prompt_guard_metadata_audit.md](/Users/apoorvasrivastava/Documents/Repo/Prompt2Pages/docs/step_j3_4a_prompt_guard_metadata_audit.md) records authenticated access to `meta-llama/Llama-Prompt-Guard-2-86M` at revision `a8ded8e697ce7c355e395a0df51f94adb4a2fd27`.
- The exact `config.json`, `tokenizer_config.json`, `special_tokens_map.json`, and `tokenizer.json` were downloaded and hashed. No weight file was downloaded.
- The metadata confirms `DebertaV2ForSequenceClassification`, binary semantics in the official model card, and a 512-token model limit. The local config and official API metadata both omit `num_labels`, `id2label`, and `label2id`.
- **J3-D1 remains UNRESOLVED.** The official documentation names `benign` and `malicious` but does not establish their numeric indices. The J3 schema and Prompt Guard default-unavailable behavior remain unchanged.
