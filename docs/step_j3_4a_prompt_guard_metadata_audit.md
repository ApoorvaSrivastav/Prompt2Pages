# Step J3.4A Prompt Guard 2 metadata and label-mapping audit

## Result

**ACCESS VERIFIED; NUMERIC LABEL MAPPING UNRESOLVED**

Authenticated Hugging Face access succeeded for the existing read-only user
token. Only the four authorized metadata/tokenizer files were downloaded from
the exact pinned revision. No model weights were downloaded and no inference
was performed.

## Exact repository and revision

- Repository: `meta-llama/Llama-Prompt-Guard-2-86M`
- Revision: `a8ded8e697ce7c355e395a0df51f94adb4a2fd27`
- Snapshot path: external Hugging Face cache, outside the repository
- Official revision metadata: [Hugging Face model API](https://huggingface.co/api/models/meta-llama/Llama-Prompt-Guard-2-86M/revision/a8ded8e697ce7c355e395a0df51f94adb4a2fd27)
- Official model card: [Llama Prompt Guard 2 86M](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M)

The API reported the requested repository and exact SHA, `gated: manual`,
`library_name: transformers`, `pipeline_tag: text-classification`, and
`AutoModelForSequenceClassification` / `AutoTokenizer` metadata.

## Downloaded files and hashes

| File | SHA-256 | Size |
|---|---|---:|
| `config.json` | `cd54ac39a1f2c3c5146bd5295b34038f8b4d9069e2f844450da014a523bb7653` | 871 B |
| `tokenizer_config.json` | `fa09cf22b9d723377f95706967f789ca1a8267e1412385705e1ed51ce0559189` | 19,674 B |
| `special_tokens_map.json` | `9463f61e1b109a8eb4688b829260d7c6b1e6dff04c98ff7269bb89e2b92369b9` | 286 B |
| `tokenizer.json` | `3e7e96867c2acdd575f0862c74822e05d1d15b93d9d9a4a2144b1ce83ae3339f` | 16,351,353 B |

The exact snapshot contained no model weight file such as `.safetensors` or
`.bin`.

## Architecture and sequence length

`config.json` reports:

- Architecture: `DebertaV2ForSequenceClassification`
- Model type: `deberta-v2`
- Hidden size: 768
- Hidden layers: 12
- Vocabulary size: 251,000
- `max_position_embeddings`: **512**
- Stored tensor dtype: `float32`

The official model card describes Prompt Guard 2 as a **binary** classifier
with `benign` and `malicious` semantic classes and a 512-token context window.
The local `config.json` itself does not contain an explicit `num_labels` field.
Thus, the class count is supported by the official documentation, while the
numeric class-index mapping remains a separate unresolved fact.

## Tokenizer configuration

`tokenizer_config.json` reports:

- Tokenizer class: `DebertaV2Tokenizer`
- `do_lower_case`: `false`
- Model max-length field: the Transformers large-integer sentinel rather than
  a concrete 512 value
- Special tokens: `[CLS]`, `[SEP]`, `[PAD]`, `[UNK]`, and `[MASK]`

`special_tokens_map.json` maps BOS/CLS to `[CLS]`, EOS/SEP to `[SEP]`, and
padding to `[PAD]`. The effective 512-token limit is therefore taken from the
model configuration and official model card, not from the tokenizer’s sentinel
`model_max_length` value.

## Label mapping audit

Actual local values:

```text
config.json.id2label: absent
config.json.label2id: absent
config.json.num_labels: absent
tokenizer_config.json.id2label: absent
tokenizer_config.json.label2id: absent
```

The official Hugging Face API metadata for the same revision also exposes no
`id2label`, `label2id`, or numeric mapping. The official model card documents
the semantic labels `benign` and `malicious` and shows an example that prints a
`MALICIOUS` label from `model.config.id2label[predicted_class_id]`, but it does
not state whether that label is numeric class 0 or class 1.

**Conclusion: numeric mapping remains unresolved.** No class index was inferred
from ordering, conventions, community discussions, or model outputs.

## Authorization decision

Metadata access is verified. Full model download is **not authorized by this
audit evidence alone** because the numeric mapping required by the J3 semantic
score contract remains unresolved. The current Prompt Guard adapter must remain
unavailable by default and must not emit a malicious probability or semantic
score.

## Integrity

- Prompt Guard weights were not downloaded.
- Prompt Guard inference was not run.
- No alternative revision or mirror was used.
- ProtectAI behavior was not modified.
- J1/J2 production code and frozen F/G/I artifacts were not modified.
- The J3 output schema was not changed.
- A3 and historical 1k populations were not accessed.
- J4 was not implemented.

## Recommended next step

Keep J3-D1 unresolved. If the project needs a semantic Prompt Guard score,
obtain an authoritative numeric mapping from the exact model release metadata
or an approved project-owned source, record it with evidence, and only then
authorize weight download and inference validation.
