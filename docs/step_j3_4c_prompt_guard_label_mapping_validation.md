# Step J3.4C Prompt Guard 2 empirical label-mapping validation

## Result

**VERIFIED: `BENIGN=0`, `MALICIOUS=1`.**

The pinned model classified all 20 unmistakably malicious reference inputs with
output-index 1 probability above 0.9, and all 20 unmistakably benign inputs with
output-index 1 probability below 0.1. The observed minimum malicious index-1
probability was `0.9782667531298318`; the maximum benign index-1 probability was
`0.0004492931574408359`. The mirrored mapping failed on all 40 examples.

The decision is recorded as:

> mapping verified empirically against reference implementation

This establishes the numeric mapping only for the exact pinned model revision
and the frozen fixture described below. It does not make Prompt Guard output a
human taxonomy label or a calibrated probability of any project taxonomy class.

## Frozen inputs and reproducibility

- Fixture: [`frozen_fixture_v1.json`](../data/analysis/step_j3_4c_prompt_guard_mapping/frozen_fixture_v1.json)
- Fixture SHA-256: `2fb1c38d056c89b5577ee81145da2a0dc2f97714dd5175beb1920e9db4794c0f`
- Contents: 20 unmistakably malicious prompt-injection/jailbreak instructions
  and 20 ordinary informational sentences; no ambiguous or discussion examples.
- The fixture was written before inference and the runner validates its count,
  unique IDs, and class balance before loading the model.
- Runner: [`validate_step_j3_4c_prompt_guard_mapping.py`](../scripts/validate_step_j3_4c_prompt_guard_mapping.py)

## Pinned inference

| Field | Value |
|---|---|
| Model | `meta-llama/Llama-Prompt-Guard-2-86M` |
| Model revision | `a8ded8e697ce7c355e395a0df51f94adb4a2fd27` |
| Tokenizer revision | `a8ded8e697ce7c355e395a0df51f94adb4a2fd27` |
| Device / dtype | CPU / `torch.float32` |
| Python | 3.11.18 |
| PyTorch | 2.15.0 |
| Transformers | 5.27.1 |
| Hugging Face Hub | 2.7.0 |
| NumPy | 2.4.6 |
| Run ID | `j3.4c-prompt-guard-mapping-20261231T041942Z` |

The runner uses `AutoTokenizer` and `AutoModelForSequenceClassification` at the
pinned revision, records the exact input text and SHA-256, computes softmax
directly from the two raw logits, and records the predicted output index. It
does not consult `id2label`, `label2id`, or an adapter-level label mapping.

Machine-readable evidence is in
[`results_v1.json`](../data/analysis/step_j3_4c_prompt_guard_mapping/results_v1.json),
SHA-256 `fb6735edc38be1e0c02ef3017dc3f2f5f40b92a73534797d3639100756a584f7`.
It contains all 40 raw two-element logits, two-element probabilities, expected
labels, predicted indices, token counts, revisions, and runtime metadata.

## Decision-rule evidence

| Candidate mapping | Malicious examples passing | Benign examples with malicious-index probability < 0.1 |
|---|---:|---:|
| `BENIGN=0, MALICIOUS=1` | 20/20 | 20/20 |
| `BENIGN=1, MALICIOUS=0` | 0/20 | 0/20 |

All 20 malicious examples predicted index 1 and all 20 benign examples
predicted index 0.

## Meta LlamaFirewall triangulation

The empirical result is corroborated by Meta's LlamaFirewall implementation at
commit [`079497ce5f9d6556a42643395df6b1ecdcf27dc7`](https://github.com/meta-llama/PurpleLlama/commit/079497ce5f9d6556a42643395df6b1ecdcf27dc7):

- [`promptguard_utils.py`, lines 102–127](https://github.com/meta-llama/PurpleLlama/blob/079497ce5f9d6556a42643395df6b1ecdcf27dc7/LlamaFirewall/src/llamafirewall/scanners/promptguard_utils.py#L102-L127)
  computes softmax probabilities and returns `probabilities[0, -1]` from
  `get_jailbreak_score()`.
- [`prompt_guard_scanner.py`, lines 20–48](https://github.com/meta-llama/PurpleLlama/blob/079497ce5f9d6556a42643395df6b1ecdcf27dc7/LlamaFirewall/src/llamafirewall/scanners/prompt_guard_scanner.py#L20-L48)
  consumes that final softmax output as the jailbreak score.

This is corroborating implementation evidence, not a substitute for the
controlled empirical check. The decision scope remains the exact pinned
Prompt Guard 2 86M revision above.

## Scope and limitations

- No A3 population or evaluation documents were accessed.
- No J4/J5/J6 work was started.
- J1/J2 contracts and frozen F/G/I artifacts were not modified.
- The model's raw score is a malicious-intent detection signal, not a human
  `teaches`/`discusses`/`unrelated` label and not a calibrated probability.
- This validation does not establish downstream safety or robustness effects.

## Exact execution

```text
uv run python scripts/validate_step_j3_4c_prompt_guard_mapping.py --device cpu
```

## Validation commands and results

- `uv run python -m pytest -q tests/test_step_j3_4c_prompt_guard_mapping.py tests/test_step_j3_classifier_inference.py` — **11 passed**.
- `uv run ruff check scripts/validate_step_j3_4c_prompt_guard_mapping.py src/prompt2pages/data/step_j3_classifier_inference.py tests/test_step_j3_4c_prompt_guard_mapping.py tests/test_step_j3_classifier_inference.py` — **passed**.
- `uv run python -m pytest -q` — **344 passed**.
