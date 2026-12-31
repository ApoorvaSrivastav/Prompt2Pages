# Step L2 — candidate retrieval only

Both runs independently checked source text hashes, K2 identity and provenance, J1 scores and entry IDs, both decisions, ordered partitions, tiers and checksums.

- Run 1: {"documents": 50000, "status": "PASS", "tier_1": 68, "tier_2": 1545, "zero_hits": 48387}
- Run 2: {"documents": 50000, "status": "PASS", "tier_1": 68, "tier_2": 1545, "zero_hits": 48387}

Counts: {"active_candidates": 1613, "active_percent": 3.226, "active_rejections": 48387, "all_documents": 50000, "candidate_tiers": 1613, "exactly_one_hit": 1545, "historical_candidates": 68, "historical_rejections": 49932, "tier_1": 68, "tier_2": 1545, "two_or_more_hits": 68, "zero_hits": 48387}

Use active_candidate for v2; stage1_pass remains historical v1. A zero-hit rejection cannot be recovered by later stages. Precision and recall are unmeasured.

Recheck: `python scripts/run_step_l2_lexical_retrieval.py --verify`
