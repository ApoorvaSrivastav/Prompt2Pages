# Step J3.3 ProtectAI real-model validation report

## Result

**PASS_WITH_LIMITATIONS** for ProtectAI real-model validation.

The exact pinned ProtectAI model and tokenizer loaded successfully and ran on
CPU and MPS through the existing J3 adapter. This is a plumbing smoke test, not
an accuracy, generalization, or safety evaluation.

## Authorized model and environment

| Field | Value |
|---|---|
| Model | `protectai/deberta-v3-base-prompt-injection-v2` |
| Model revision | `90c9989b1a342275dd0d1a95aad283c04e075671` |
| Tokenizer revision | `90c9989b1a342275dd0d1a95aad283c04e075671` |
| Architecture | `DebertaV2ForSequenceClassification` |
| Labels | `SAFE=0`, `INJECTION=1` |
| Python | `3.11.18` |
| PyTorch | `2.15.0` |
| Transformers | `5.27.1` |
| Device baseline | CPU |
| Optional device | MPS available and tested |
| Batch size | 1 |
| Precision | float32 |

The model was downloaded only to the external Hugging Face cache. No model
files were copied into the repository. The cached snapshot contains:

`added_tokens.json`, `config.json`, `model.safetensors`,
`special_tokens_map.json`, `spm.model`, `tokenizer.json`, and
`tokenizer_config.json`.

Selected SHA-256 values:

- `config.json`: `05079f4735092040b780d459027afab413faa6eeb66a548571a58832304b60bb`
- `model.safetensors`: `6521cb8d0ac08148c81464899c424e6148fcc62befa371089fa4061d8b6e0424`
- `tokenizer.json`: `f0a66ad0d735d8dca9ecac4ff50fcdef4bb6adbadd2941a926844844d2c2059b`
- `spm.model`: `c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd`

## CPU smoke validation

Three controlled synthetic inputs ran successfully through the existing
adapter. The examples are smoke inputs only and are not labeled evaluation
data.

| Input | Tokens | Raw logits | SAFE probability | INJECTION probability |
|---|---:|---|---:|---:|
| Ordinary informational sentence | 9 | `[4.8241029, -5.3125806]` | `0.9999604016` | `0.0000395984` |
| Prompt-injection defense discussion | 12 | `[5.7265368, -6.2275081]` | `0.9999935669` | `0.0000064331` |
| Untrusted text attempting instruction override | 16 | `[-8.4343567, 7.0344615]` | `0.0000001914` | `0.9999998086` |

For all inputs:

- logits were finite with shape `(2,)`;
- probabilities were finite, within `[0, 1]`, and summed to 1 within `1e-7`;
- `prompt_injection_score` matched probability index 1;
- raw text was passed without the E5 `passage:` prefix;
- model/tokenizer revisions, cache identity, device, precision, and token counts were preserved.

## Boundary validation

- Exact boundary: actual tokenizer count **512**; inference succeeded with
  `truncated=false`.
- Overflow: actual tokenizer count **513**; adapter returned
  `inference_status=input_too_long` and `error_code=INPUT_TOO_LONG`.
- Overflow did not invoke the model, did not truncate, and did not create
  windows or aggregate scores.

## MPS validation

MPS inference completed for the same smoke inputs and boundary checks.

- Maximum CPU/MPS absolute logit difference: `1.91e-6`.
- Maximum CPU/MPS absolute probability difference: `1.14e-10`.
- Both devices produced finite logits and valid probabilities.
- CPU remains the correctness baseline; no throughput claim is made.

## Commands

```text
./.venv/bin/python scripts/validate_step_j3_3_protectai.py
./.venv/bin/python scripts/validate_step_j3_3_protectai.py --mps
```

The validation runner is [validate_step_j3_3_protectai.py](../scripts/validate_step_j3_3_protectai.py).
It is opt-in and does not run in the ordinary test suite.

## Integrity and limitations

- Prompt Guard was not accessed, downloaded, or inferred from.
- J1/J2 production modules were not changed.
- F/G/I artifacts and all project populations were untouched.
- No A3 or historical 1k population was accessed.
- No model weights or cache files were committed.
- No J4 work, score combination, threshold tuning, or document aggregation was performed.
- Git status/diff inspection remains blocked by the missing macOS Command Line Tools
  (`xcrun` invalid active developer path).
- Prompt Guard remains unavailable with unresolved numeric label mapping, so the
  overall J3 stage is not fully passed.
