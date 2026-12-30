# From Prompts to Pages — active execution status

This is the repository-local navigation record for the revised Step I boundary. It does not replace the detailed historical reports or authorize execution by itself.

## Step I revision

| Stage | Active method | Status |
|---|---|---|
| I1/I2 original | A/B lexical corpus and scores | Historical, preserved; A/B are active auxiliary evidence |
| I3 original | A/B candidate proposals | Historical, superseded for revised lexicon |
| I3.0 original | A/B clustering of 2,109 high-priority candidates | Historical, superseded for revised lexicon |
| I1.1 | Add unrelated chunks | **Complete: additive artifacts validated; 173 chunks / 80 parent documents** |
| I2.1 | Compute Contrast C: related vs unrelated | **Complete with documented limitation; 2,195,038 candidates** |
| Revised I3 | C-primary selection with A/B auxiliary evidence | Complete: review prioritization only |
| Revised I3.1 | Cluster revised candidate population | Complete: clustering and corrected representatives verified |
| I4 | Human review and lexicon finalization | **Complete through I4.5: 48 reviewed representatives; frozen v1 lexicon with 6 INCLUDE, 40 EXCLUDE, 2 BORDERLINE** |

The original artifact inventory, hashes, statuses, and immutability declarations are in [step_i_artifact_status_manifest.json](../data/manifests/step_i_artifact_status_manifest.json). The fuller revision boundary and rationale are in [step_i_revised_experiment.md](step_i_revised_experiment.md).

## I1.1 completion boundary

I1.1 selected all 173 Step E master rows with final label `unrelated`, joined
them to canonical Step C5 text, and reused the original I1 lexical processing
primitives. Outputs are versioned under
[`data/lexicon/i1_1_unrelated_r1_20261229/`](../data/lexicon/i1_1_unrelated_r1_20261229/).
The machine-readable lineage and before/after historical-hash check are in
[`manifest.json`](../data/lexicon/i1_1_unrelated_r1_20261229/manifest.json),
and the reconciliation is in
[`reconciliation_report.md`](../data/lexicon/i1_1_unrelated_r1_20261229/reconciliation_report.md).
The specification-aware post-generation conformance review is recorded as
`PASS`; the manifest preserves the historical generation-time deviation
separately because the specification was unavailable when the artifacts were
originally generated.

## Stop condition after I1.1

Do not modify or regenerate original I1/I2/I3 data, rerun original clustering,
or freeze `lexicon_v1.csv` as part of I1.1/I2.1.
I1.1 and I2.1 are complete as the additive input and primary
related-versus-unrelated lexical contrast.
The authoritative output is
[`i2_contrast_c_related_vs_unrelated_v1.parquet`](../data/lexicon/i2_contrast_c_related_vs_unrelated_v1.parquet),
with provenance in [`i2_contrast_c_manifest_v1.json`](../data/lexicon/i2_contrast_c_manifest_v1.json)
and audit evidence in
[`step_i_contrast_c_audit.md`](../reports/step_i_contrast_c_audit.md).
The remaining revised stage is I4; its technical context-integrity gate is
closed, while its methodological and human-review work remains pending.

## I4 remediation closure

The 2026-12-30 technical remediation passed: the existing environment was
verified, all 9,798 context-reference occurrences and all 288 representative
contexts passed hash verification, and the historical, focused, and full test
checks passed. See the dedicated
[Step I4 context-integrity closure record](../reports/step_i4_remediation_v1/step_i4_context_integrity_closure_v1.md).

This is not I4 completion. Sampling population definition, allocation,
methodology approval, sample-manifest generation, human review, and lexicon
finalization remain pending. No evaluation data or frozen research artifacts
were accessed or modified.
