# Step E sampling protocol

## Frozen input and boundary

The eligible population is the 2,584 Step D v4 `possibly_relevant` retained
chunks, including all 943 technical/schema-failure rows. The 22 discarded rows
are excluded. Step H prompt-example datasets are not read by this workflow.

Before sampling, the runner verifies the Step D run ID, C5/C3 input hashes,
retained/discard hashes, row counts, unique IDs, parent mapping, decisions,
and bounded previous/next context against frozen C5 ordering. Any discrepancy
blocks export; upstream data is never repaired or overwritten.

## Pilot algorithm

1. Count eligible chunks and parent documents by source family.
2. Allocate 50 pilot rows to source families using the largest-remainder method
   on eligible **chunk** counts. For the current population this is GitHub 8,
   LessWrong 11, and arXiv 31.
3. Within each source family, select the allocated number of distinct parent
   documents uniformly without replacement using NumPy `default_rng` seed
   `20261224`.
4. Select one eligible chunk uniformly from each selected parent.
5. Shuffle the resulting 50 rows with the same deterministic RNG and record
   annotation order, seed, batch, algorithm, selected IDs, and rationale.

This is parent-first sampling: long documents cannot contribute more than one
chunk to the calibration pilot. Source allocation uses the actual eligible
survivor distribution, while parent selection prevents long documents from
dominating it.

## Later batches

The pilot is a calibration stage, not a final annotation dataset. After human
annotation and review, a later versioned batch may select only unannotated
eligible parents, record a new seed and batch ID, and monitor class-specific
source concentration. It must not use Qwen decisions, confidence, rationales,
failure status, source identity, publication identity, or Step H data to
predict labels or favour presumed positives. It must not overwrite the pilot.

Continue only while observed valid labels support the targets: 100–200
`teaches` and 150–300 `discusses`, with observed `unrelated` and `borderline`
counts recorded. Do not fabricate, duplicate, oversample, or relabel examples.
If the approximately 30% per-class source-family constraint prevents the
targets, report that limitation rather than relaxing it silently.
