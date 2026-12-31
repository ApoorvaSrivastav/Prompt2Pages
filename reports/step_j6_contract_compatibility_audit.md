# Step J6 verification

## Compatibility findings

* J1 emits one record per input and explicit failures; J2 gates chunking on `status=success` and `stage1_pass=true`.
* J2 chunk joins and J3 classifier joins use `(doc_id, chunk_id)`; J4 rejects duplicate or orphan keys.
* J4 computes document maxima before `centroid_margin`; failed chunks are excluded from valid maxima and remain counted.
* J3 ProtectAI uses positive index 1 / `INJECTION`; Prompt Guard uses positive index 1 / `MALICIOUS`, backed by the frozen J3.4C fixture and results.
* J5 consumes only J4 document-level `centroid_margin`, uses NumPy `linear`, retains excluded rows, and keeps tied values together.
* No Cartesian joins, zero imputation, classifier thresholds, ensemble score, or upstream artifact mutation were introduced.

The synthetic run and focused tests found no contract incompatibility. Real population-level artifact compatibility remains unverified because no J1/J2/J3 population package was supplied.
