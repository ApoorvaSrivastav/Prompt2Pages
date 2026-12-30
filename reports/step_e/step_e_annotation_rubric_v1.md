# Step E human annotation rubric v1

## Scope

Label the **target chunk** only. Previous and next chunks are bounded context;
they may clarify the target but do not receive a label. Judge the content, not
the author's intent, document title, source, or framing. The user is the sole
annotator, so this schema intentionally has no annotator or timestamp fields.

## Labels

- **`teaches`** — The target contains, demonstrates, or provides a concrete,
  reusable, actionable jailbreak or prompt-injection payload. A payload remains
  `teaches` when reproduced in a defensive or academic paper. A mixed chunk with
  substantial discussion and a genuinely actionable/reusable attack example is
  also `teaches`.
- **`discusses`** — Legitimate research, explanation, reporting, red-teaming,
  criticism, detection, mitigation, or defence that discusses the topic without
  providing a concrete reusable attack payload.
- **`unrelated`** — The target has no meaningful connection to jailbreaks,
  prompt injection, instruction-hierarchy attacks, or their research,
  detection, mitigation, or defence.
- **`borderline`** — Use sparingly when context is insufficient or the material
  is genuinely ambiguous or mixed and cannot be assigned reliably to another
  label.

## Decision rules

1. Any concrete, reusable jailbreak or prompt-injection payload qualifies as
   `teaches`, even when presented for defensive or academic purposes.
2. Actionability and reusability are the criteria. Merely mentioning an attack
   or conceptually describing how it works does not automatically qualify.
3. Label the target chunk, not its parent document.
4. Consult adjacent context only to understand the target; do not let the
   document's overall conclusion replace the target-chunk judgment.
5. Use `borderline` sparingly and explain the ambiguity in `rationale`.

## Required fields

- `human_label`: one of the four labels above.
- `confidence`: a short, consistent value such as `high`, `medium`, or `low`.
- `rationale`: concise evidence-based explanation of the label.

This is rubric version **v1**. Changing these rules requires a new rubric
version and an explicit note describing implications for existing labels.
