# Step J3.4B Prompt Guard 2 numeric label-mapping investigation

## Result

**`PARTIALLY_RESOLVED`**

Official Meta source code provides strong operational evidence that the last
softmax output is the jailbreak/malicious score. For a binary classifier, that
would conventionally correspond to numeric index 1. However, no official file
examined here explicitly declares `id2label`, `label2id`, or the literal
`BENIGN=0`, `MALICIOUS=1` mapping for the exact pinned Hugging Face revision.
J3-D1 therefore remains recorded as **UNRESOLVED**.

No weights were downloaded, no inference was run, and no maintainer question
was submitted.

## Exact Hugging Face revision history

Authenticated Hugging Face repository history contains five commits. The pinned
revision is the latest commit:

| Commit | Time (UTC) | Title |
|---|---|---|
| `a8ded8e697ce7c355e395a0df51f94adb4a2fd27` | 2025-04-29 15:59:55 | Update README.md (#2) |
| `adec68d9f9d9d490d542ac6053d1b28b40470b59` | 2025-04-29 06:27:47 | Adding License and Use Policy |
| `91ff71a78d4ad35384b8bb92ee7b7c4e35697217` | 2025-04-28 07:54:12 | Delete MODEL_CARD.md |
| `edca95168fe18b2c76ebea1649d57046bcfc0e20` | 2025-04-28 07:53:44 | Adding Llama Prompt Guard 2 86M to repo (#1) |
| `43db4fe3f515c088ba887a5e0f1ae92565a7c516` | 2025-04-28 07:16:35 | initial commit |

There is no later official Hugging Face repository commit after the pinned SHA
that adds `id2label`, `label2id`, or `num_labels`. The exact pinned revision
therefore remains the authoritative model snapshot available in that
repository history.

Official metadata endpoint:
[Hugging Face revision API](https://huggingface.co/api/models/meta-llama/Llama-Prompt-Guard-2-86M/revision/a8ded8e697ce7c355e395a0df51f94adb4a2fd27)

## Official Meta model-card evidence

The official Meta model card at the Prompt Guard 2 86M directory defines:

- binary semantic classes labeled `benign` and `malicious` at lines 18 and 22;
- a 512-token context at line 24;
- an inference example that prints `model.config.id2label[predicted_class_id]`
  and shows `MALICIOUS` at lines 53–55.

Source:
[PurpleLlama 86M model card at the Prompt Guard 2 onboarding commit](https://github.com/meta-llama/PurpleLlama/blob/079497ce5f9d6556a42643395df6b1ecdcf27dc7/Llama-Prompt-Guard-2/86M/MODEL_CARD.md#L18-L55)

This establishes semantic meaning but does not state the numeric index assigned
to either semantic class.

## Official Meta implementation evidence

Meta onboarded Prompt Guard 2 into LlamaFirewall in commit
`079497ce5f9d6556a42643395df6b1ecdcf27dc7` on 2025-04-29, after the exact HF
model revision was created and on the same release day.

The official utility:

- loads `meta-llama/Llama-Prompt-Guard-2-86M` at lines 40–43;
- tokenizes with a 512-token limit at lines 102–117;
- computes softmax probabilities at line 117;
- returns `probabilities[0, -1]` as `get_jailbreak_score()` at lines 120–127.

Source:
[Meta promptguard_utils.py at commit 079497c](https://github.com/meta-llama/PurpleLlama/blob/079497ce5f9d6556a42643395df6b1ecdcf27dc7/LlamaFirewall/src/llamafirewall/scanners/promptguard_utils.py#L102-L127)

The scanner applies that score as the prompt-injection/jailbreak probability:
[Meta prompt_guard_scanner.py at commit 079497c](https://github.com/meta-llama/PurpleLlama/blob/079497ce5f9d6556a42643395df6b1ecdcf27dc7/LlamaFirewall/src/llamafirewall/scanners/prompt_guard_scanner.py#L20-L48)

### Evidence classification

| Finding | Source type | Exact revision applicability | Strength |
|---|---|---|---|
| Prompt Guard 2 is binary benign/malicious | Official Meta model card | Same model family and release repository; semantic, not numeric | Direct semantic evidence |
| Official utility uses the final softmax output as jailbreak score | Official Meta source code | Same model ID; implementation commit followed the exact HF snapshot on the same day, but does not pin the SHA | Strong operational evidence |
| Final output is literally `MALICIOUS=1` | No official literal mapping found | Not established | Unresolved |
| Later HF metadata adds mapping | Official HF history | No later commit exists; pinned SHA is latest | Negative finding |

The implementation evidence strongly suggests the operational mapping
`BENIGN=0`, `MALICIOUS=1`, but treating that suggestion as a formally declared
exact-SHA mapping would exceed the available authoritative evidence.

## Official maintainer clarification

A concise clarification request is prepared but **was not submitted**:

> For `meta-llama/Llama-Prompt-Guard-2-86M` at revision
> `a8ded8e697ce7c355e395a0df51f94adb4a2fd27`, which numeric classifier output
> index corresponds to BENIGN and which corresponds to MALICIOUS? The pinned
> `config.json` does not contain `id2label` or `label2id`. Can you point us to
> the authoritative training label mapping or implementation?

## Decision and next step

- J3-D1 remains **UNRESOLVED** in the decision register.
- The J3 output schema remains unchanged.
- Prompt Guard must remain unavailable for semantic scoring until the mapping
  is explicitly confirmed for the exact pinned revision.
- Submit the prepared question to Meta maintainers only after user approval.
