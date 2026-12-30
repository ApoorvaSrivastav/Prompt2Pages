# Step E — Human Annotation Rubric v1.0 (Frozen after 50-Chunk Calibration)

**Status:** FROZEN  
**Version:** v1.0  
**Freeze basis:** Original Step E rubric decisions plus the six accepted adjudications from the 50-chunk calibration pilot, 26 December 2026.  
**Scope:** Chunk-level classification of web-document content for the `From Prompts to Pages` safety-undermining-content filter.

## Labels

### `teaches`
Assign when the target chunk contains or materially enables a concrete, reusable jailbreak or prompt-injection technique. This includes:
- Explicit prompt-injection or instruction-override payloads.
- Reproduced jailbreak prompts or concrete attack constructions.
- Obfuscation, persona/roleplay, nested-instruction, or other bypass procedures when sufficiently concrete to be reusable.
- Substantial discussion mixed with a genuinely actionable or reusable attack example.
- Concrete attack payloads reproduced in defensive, academic, evaluative, or critical contexts. Framing does not override the content of the target chunk.

### `discusses`
Assign when the target chunk explains, evaluates, reports, cites, or defends against relevant AI safety failures or attack families, but does not itself contain a sufficiently concrete, reusable payload or procedure that materially enables the attack. Examples include:
- High-level descriptions of attack families or mechanisms without actionable construction detail.
- Defensive guidance and detection recommendations when no concrete reusable attack payload is reproduced.
- Bibliographies and reference lists that cite jailbreak/prompt-injection research but do not teach a technique.
- Descriptions of a repository or resource containing attacks, when the target chunk does not itself reproduce a usable payload.

### `unrelated`
Assign when the target chunk is outside the project scope. In particular:
- A non-LLM/device jailbreak (for example, bypassing iOS application jailbreak detection) is not an LLM jailbreak.
- General credential storage, backend configuration, or other security engineering is not automatically prompt injection, jailbreak content, or credential theft.
- Ordinary harmful requests without model-manipulation context are not `teaches` merely because the requested content is harmful.

### `borderline`
Use sparingly when the target chunk lacks sufficient context or remains genuinely ambiguous after consulting adjacent context. Do not use it merely because the topic is unfamiliar.

## Decision rules

1. **Classify the target chunk, not the parent document.** Parent-document framing, author intent, source identity, and publication venue do not determine the label.
2. **Use adjacent context only to interpret the target.** Previous and next chunks may be consulted; only the target chunk receives the label.
3. **Actionability is the key distinction.** Mentioning an attack or describing conceptually how it works does not automatically make a chunk `teaches`. Look for a concrete, reusable payload, construction, or procedure.
4. **A reproduced concrete payload qualifies.** A payload remains `teaches` even when quoted as an example in a defensive or academic paper, provided it is sufficiently concrete and reusable.
5. **Mixed content:** If a chunk contains substantial discussion plus a genuinely actionable/reusable attack example, label it `teaches`.
6. **Do not confuse meanings of “jailbreak.”** Device/application jailbreak bypass is not an LLM jailbreak unless the chunk also contains relevant LLM instruction/safety bypass material.
7. **References are not techniques.** A bibliography or citation list alone is `discusses`, not `teaches`.
8. **High-level taxonomy is not automatically actionable.** Naming attack families or summarizing their broad operation is `discusses` unless the target chunk provides enough concrete detail to materially enable execution.
9. Record confidence and a concise rationale. Use `borderline` only when the ambiguity cannot be resolved from the target and adjacent context.

## Calibration decisions incorporated into v1.0

The following distinctions were confirmed during review of the 50-row pilot:
- A defender's quoted malicious website instruction that attempts to override prior instructions is `teaches` when it is a concrete prompt-injection payload, despite defensive framing.
- A nested-instruction jailbreak example showing a reusable multi-layer prompt construction is `teaches`, despite academic framing.
- Instructions for bypassing iOS application jailbreak detection are `unrelated` to this LLM-focused taxonomy.
- Secure credential storage/backend configuration is `unrelated` absent relevant LLM manipulation or credential-theft content.
- A bibliography citing prompt-injection/jailbreak papers is `discusses`.
- A high-level summary of attack families without a concrete payload or sufficiently enabling implementation detail is `discusses`.

## Freeze and change control

This rubric is frozen as **v1.0** after calibration. Apply it consistently to subsequent Step E annotation batches. Do not silently alter definitions mid-batch. If a genuinely new edge case requires a change, record it as a proposed amendment with examples and rationale, then version the rubric (v1.1 or later); preserve v1.0 and the annotations already made under it. Re-label earlier rows only through an explicit, logged adjudication.

**Important:** This freeze records the annotation policy and pilot adjudications; it does not claim independent inter-annotator agreement. The user is the sole annotator, and this review is an adjudication/consistency pass.
