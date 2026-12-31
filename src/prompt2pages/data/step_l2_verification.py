"""Reconstruct each expected L2 row from K2 and A3, not from L2 summaries."""

import hashlib
from collections import Counter
from datetime import datetime

from prompt2pages.data import step_l2_lexical_retrieval as l2
from prompt2pages.data.step_j1_lexical_filter import score_document

EXPECTED = {
    "all_documents": 50000,
    "active_candidates": 1613,
    "active_rejections": 48387,
    "candidate_tiers": 1613,
    "zero_hits": 48387,
    "exactly_one_hit": 1545,
    "two_or_more_hits": 68,
    "tier_1": 68,
    "tier_2": 1545,
    "historical_candidates": 68,
    "historical_rejections": 49932,
    "active_percent": 3.226,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_manifest(out, m):
    require(m["inputs_sha256"] == l2.inputs(), "Input checksums")
    require(
        m["j1"] == l2.read(l2.RUN)["frozen_i4_j1"]
        and m["input_count"] == 50000
        and m["stage"] == "L2",
        "Input provenance",
    )
    require(
        m["policy"]
        == {
            "retrieval_policy_version": "v2",
            "active_threshold_operator": ">=",
            "active_threshold_value": 1,
            "historical_policy_version": "v1",
            "historical_threshold_operator": ">=",
            "historical_threshold_value": 2,
        },
        "Policy metadata",
    )
    require(
        datetime.fromisoformat(m["timestamp"]).tzinfo
        and m["git_commit"]
        and m["python"]
        and all(m["packages"][k] for k in ("pyarrow", "pandas", "numpy")),
        "Runtime provenance",
    )
    names = {f"{n}.parquet" for n in l2.FILES} | {"summary.json"}
    if "verification" in m:
        names.add("verification_report.md")
    require(
        m["outputs_sha256"] == {n: l2.sha256_file(out / n) for n in names},
        "Output checksums",
    )
    require(
        m["counts"] == l2.read(out / "summary.json") == EXPECTED, "Regression counts"
    )


def consume(stream, expected, name):
    require(
        next(stream, None) == expected,
        f"Missing, unexpected or changed record in {name}",
    )


def verify(out, m):
    verify_manifest(out, m)
    lex = l2.frozen()
    # Only compact hashes and matched IDs are indexed; never retain source texts.
    index = {}
    for source in l2.rows(l2.SOURCE, ["document_id", "text", "text_hash"]):
        key = source["document_id"]
        digest = hashlib.sha256(source["text"].encode()).hexdigest()
        require(
            key and key not in index and digest == source["text_hash"], "A3 identity"
        )
        score = score_document(key, source["text"], lex)
        require(
            score["status"] == "success" and score.pop("doc_id") == key, "J1 failure"
        )
        index[key] = (digest, score)
    streams = {n: l2.rows(out / f"{n}.parquet") for n in l2.FILES}
    counts = Counter()
    hashes = set()
    previous = ""
    for parent, old in zip(l2.rows(l2.POP), l2.rows(l2.RESULTS), strict=True):
        key = parent["document_id"]
        require(
            key > previous
            and key in index
            and parent["split_assignment"] == "evaluation",
            "K2 identity",
        )
        previous = key
        digest, score = index.pop(key)
        require(digest == parent["content_sha256"] and digest not in hashes, "K2 hash")
        hashes.add(digest)
        base = (
            parent
            | score
            | {
                "source_text_hash": digest,
                "text_reference": str(l2.SOURCE.relative_to(l2.ROOT)),
            }
        )
        require(base == old, "Experiment 1 differs from J1 or K2")
        h = score["lex_hits"]
        tier = None if h == 0 else "tier_2" if h == 1 else "tier_1"
        expected = (
            base
            | m["policy"]
            | {
                "active_candidate": h > 0,
                "historical_candidate": h > 1,
                "candidate_tier": tier,
                "zero_hits": h == 0,
                "exactly_one_hit": h == 1,
                "two_or_more_hits": h > 1,
            }
        )
        # Strict, ordered equality of each filtered stream proves disjointness and coverage.
        consume(streams["all_documents"], expected, "all_documents")
        if tier:
            consume(streams["active_candidates"], expected, "active_candidates")
            consume(streams["candidate_tiers"], expected, "candidate_tiers")
        else:
            consume(streams["active_rejections"], expected, "active_rejections")
        counts[tier or "zero_hits"] += 1
    for name, stream in streams.items():
        require(next(stream, None) is None, f"Extra row in {name}")
    require(
        not index
        and len(hashes) == 50000
        and counts == {"tier_1": 68, "tier_2": 1545, "zero_hits": 48387},
        "Population or tier counts",
    )
    result = dict(status="PASS", documents=len(hashes), **counts)
    if "verification" in m:
        require(m["verification"] == [result, result], "Verification receipts")
    return result
