"""L2: annotate verified Experiment 1 features without changing J1 stage1_pass."""

import json
import platform
import subprocess
from contextlib import ExitStack
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prompt2pages.data import step_j1_lexical_filter as j1
from prompt2pages.data.step_l1_lexical_filter import sha256_file

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "outputs/step_l2"
EXP = ROOT / "data/analysis/experiment1_50k_lexicon_lookup_v1_20261231"
RUN = EXP / "experiment1_run_manifest.json"
RESULTS = EXP / "experiment1_50k_results.parquet"
K2 = ROOT / "data/processed/step_k2_population_freeze_v1_20261231"
POP = K2 / "population.parquet"
FREEZE = K2 / "k2_freeze_manifest.json"
SOURCE = ROOT / "data/processed/fineweb-eval-50k-a3-20261222T165502Z/documents.parquet"
I4 = ROOT / "data/lexicon/step_i4_5_lexicon_v1_20261230"
POLICY = {
    "retrieval_policy_version": "v2",
    "active_threshold_operator": ">=",
    "active_threshold_value": 1,
    "historical_policy_version": "v1",
    "historical_threshold_operator": ">=",
    "historical_threshold_value": 2,
}
FILES = ("all_documents", "active_candidates", "active_rejections", "candidate_tiers")


def frozen():
    return j1.load_frozen_lexicon(
        I4 / "lexicon_v1.parquet",
        I4 / "lexicon_manifest_v1.json",
        metadata_path=I4 / "lexicon_metadata_v1.json",
    )


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    with path.open("x", encoding="utf8") as stream:
        stream.write(json.dumps(data, sort_keys=True, indent=2) + "\n")


def inputs():
    # Pin the complete historical checksum inventory, not just the distribution.
    if (
        sha256_file(RUN)
        != "f5b872f1d0c356c3436c4ed78b8f60a5e06388f3639d0f1fe4cfcf1a39699f0c"
    ):
        raise ValueError("Experiment 1 manifest changed")
    run = read(RUN)
    checks = run["input"]["checksums"] | {
        v["path"]: v["sha256"] for v in run["outputs"].values()
    }
    for path, digest in checks.items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError(f"Checksum mismatch: {path}")
    freeze = read(FREEZE)
    if (
        freeze["integrity"]["population_manifest_sha256"]
        != checks[str(POP.relative_to(ROOT))]
        or freeze["population"]["total_documents"] != 50000
    ):
        raise ValueError("K2 freeze mismatch")
    for path in [
        RUN,
        EXP / "experiment1_summary.json",
        EXP / "experiment1_verification_report.json",
        Path(j1.__file__),
        Path(j1.__file__).with_name("step_i4_lexicon.py"),
        Path(j1.__file__).with_name("step_i.py"),
        ROOT / "scripts/run_experiment1_50k_lexicon_lookup.py",
    ]:
        checks[str(path.relative_to(ROOT))] = sha256_file(path)
    return checks


def rows(path, columns=None):
    for batch in pq.ParquetFile(path).iter_batches(512, columns=columns):
        yield from batch.to_pylist()


def annotate(row, allowed):
    hits = row.get("lex_hits")
    ids = row.get("matched_entry_ids")
    if (
        row.get("status") != "success"
        or type(hits) is not int
        or hits < 0
        or not isinstance(ids, list)
        or len(ids) != hits
        or len(set(ids)) != hits
        or not set(ids) <= allowed
        or type(row.get("lex_score")) is not float
        or row["lex_score"] != hits
        or row.get("stage1_pass") is not (hits >= 2)
    ):
        raise ValueError("Invalid J1 result")
    return (
        row
        | POLICY
        | {
            "active_candidate": hits >= 1,
            "historical_candidate": hits >= 2,
            "candidate_tier": "tier_1"
            if hits >= 2
            else "tier_2"
            if hits == 1
            else None,
            "zero_hits": hits == 0,
            "exactly_one_hit": hits == 1,
            "two_or_more_hits": hits >= 2,
        }
    )


def validate_identity(parent, row, previous, hashes):
    key = parent["document_id"]
    digest = parent["content_sha256"]
    if not key or key <= previous or not digest or digest in hashes:
        raise ValueError("Duplicate or unordered K2 identity")
    if any(row[k] != v for k, v in parent.items()) or row["source_text_hash"] != digest:
        raise ValueError("Population identity or provenance mismatch")
    hashes.add(digest)
    return key


def build(out):
    checks = inputs()
    lex = frozen()
    allowed = {e.entry_id for e in lex.entries}
    schema = pq.ParquetFile(RESULTS).schema_arrow
    for k, v in POLICY.items():
        schema = schema.append(pa.field(k, pa.scalar(v).type))
    for k in (
        "active_candidate",
        "historical_candidate",
        "candidate_tier",
        "zero_hits",
        "exactly_one_hit",
        "two_or_more_hits",
    ):
        schema = schema.append(
            pa.field(k, pa.string() if k == "candidate_tier" else pa.bool_())
        )
    out.mkdir(parents=True, exist_ok=False)
    counts = dict.fromkeys(FILES, 0)
    previous = ""
    hashes = set()
    parents = rows(POP)
    tier1 = 0
    with ExitStack() as stack:
        writers = {
            n: stack.enter_context(
                pq.ParquetWriter(out / f"{n}.parquet", schema, compression="zstd")
            )
            for n in FILES
        }
        for batch in pq.ParquetFile(RESULTS).iter_batches(1024):
            records = []
            for row in batch.to_pylist():
                parent = next(parents, None)
                if parent is None:
                    raise ValueError("Unexpected record")
                previous = validate_identity(parent, row, previous, hashes)
                records.append(annotate(row, allowed))
            candidates = [r for r in records if r["active_candidate"]]
            tier1 += sum(r["historical_candidate"] for r in candidates)
            for name, part in zip(
                FILES,
                (
                    records,
                    candidates,
                    [r for r in records if not r["active_candidate"]],
                    candidates,
                ),
                strict=True,
            ):
                counts[name] += len(part)
                if part:
                    writers[name].write_table(pa.Table.from_pylist(part, schema=schema))
    if next(parents, None) is not None or len(hashes) != 50000:
        raise ValueError("Missing population records")
    active = counts["active_candidates"]
    summary = counts | {
        "zero_hits": counts["active_rejections"],
        "exactly_one_hit": active - tier1,
        "two_or_more_hits": tier1,
        "tier_1": tier1,
        "tier_2": active - tier1,
        "historical_candidates": tier1,
        "historical_rejections": len(hashes) - tier1,
        "active_percent": 100 * active / len(hashes),
    }
    write(out / "summary.json", summary)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "stage": "L2",
        "policy": POLICY,
        "inputs_sha256": checks,
        "input_count": len(hashes),
        "counts": summary,
        "j1": read(RUN)["frozen_i4_j1"],
        "order": "document_id ascending",
        "stage1_pass": "historical v1 only",
        "git_commit": commit.stdout.strip() or "unavailable: " + commit.stderr.strip(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("pandas", "pyarrow", "numpy")},
        "timestamp": datetime.now(UTC).isoformat(),
        "outputs_sha256": {p.name: sha256_file(p) for p in sorted(out.iterdir())},
    }
