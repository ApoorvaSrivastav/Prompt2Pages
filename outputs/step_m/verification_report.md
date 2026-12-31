# Step M — candidate chunking

Independent verification: PASS twice, identical results. This checks integrity,
not model performance. No inference or rejection scoring was performed.

1613 of 1613 documents succeeded;
0 failed. Generated 8252 chunks.
Maximum complete input: 512 tokens.
Validated 6639 adjacent pairs with 64 source tokens
of overlap. Source token and character spans are zero-based and half-open.
Frozen J2 shrinks windows to fit the prefix and special tokens, so 448 is
nominal only. Actual source strides: {'442': 3, '443': 126, '444': 6483, '445': 21, '446': 4, '447': 2}.

Tier coverage: {'tier_1': {'input': 68, 'successful': 68}, 'tier_2': {'input': 1545, 'successful': 1545}}. Failures: {}.
Source text is referenced by L2; only candidate IDs were selected from K2/A3.
Human review pending. Recheck with
`HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_step_m_candidate_chunking.py --verify`.
