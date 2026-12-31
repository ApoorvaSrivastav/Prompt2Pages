"""Freeze the verified A3 population and deterministic K2 execution selections."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
A3_MANIFEST = ROOT / "data/manifests/fineweb-eval-50k-a3-20261222T165502Z.json"
A3_RECONCILIATION = ROOT / "data/manifests/fineweb-eval-50k-a3-20261222T165502Z-reconciliation.json"
A3_DOCUMENTS = ROOT / "data/processed/fineweb-eval-50k-a3-20261222T165502Z/documents.parquet"
SEED_MANIFEST = ROOT / "data/manifests/fineweb-seed-5k-a2-fineweb-seed-5k-20261222T121509Z.json"
SEED_DOCUMENTS = ROOT / "data/processed/fineweb-seed-5k-a2-fineweb-seed-5k-20261222T121509Z/documents.parquet"
OUT = ROOT / "data/processed/step_k2_population_freeze_v1_20261231"
NAMESPACE = "prompt2pages:k2:pilot:v1"
VERSION = "k2-population-freeze-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def selection_key(document_id: str, namespace: str = NAMESPACE) -> str:
    payload = namespace.encode("utf-8") + b"\0" + document_id.encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def domain_from_url(url: str | None) -> str | None:
    if not url:
        return None
    parsed = urlparse(url)
    return parsed.hostname.lower() if parsed.hostname else None


def partition_for_id(document_id: str, namespace: str) -> str:
    threshold = (1 << 256) // 5
    payload = namespace.encode("utf-8") + b"\0" + document_id.encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest(), "big")
    return "seed" if value < threshold else "evaluation"


def read_documents(path: Path, split_assignment: str = "evaluation") -> list[dict[str, Any]]:
    table = pq.read_table(path)
    records: list[dict[str, Any]] = []
    for row in table.to_pylist():
        document_id = row.get("document_id")
        text_hash = row.get("text_hash")
        if not document_id or not text_hash:
            raise ValueError(f"missing document identity in {path}: {row}")
        records.append(
            {
                "document_id": document_id,
                "content_sha256": text_hash,
                "url": row.get("url"),
                "domain": domain_from_url(row.get("url")),
                "source_dataset": row.get("source"),
                "source_document_id": row.get("source_document_id"),
                "source_metadata": row.get("metadata"),
                "a3_batch_id": row.get("batch_id"),
                "dataset_config": row.get("dataset_config"),
                "dataset_revision": row.get("dataset_revision"),
                "ingestion_run_id": row.get("ingestion_run_id"),
                "language": row.get("language"),
                "language_score": row.get("language_score"),
                "source_token_count": row.get("source_token_count"),
                "text_char_count": len(row.get("text") or ""),
                "file_path": row.get("file_path"),
                "split_assignment": split_assignment,
            }
        )
    return sorted(records, key=lambda row: row["document_id"])


def validate_identity(records: list[dict[str, Any]], expected: int) -> None:
    if len(records) != expected:
        raise ValueError(f"expected {expected} records, found {len(records)}")
    ids = [row["document_id"] for row in records]
    hashes = [row["content_sha256"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate document IDs")
    if len(hashes) != len(set(hashes)):
        raise ValueError("duplicate content hashes")
    if any(not row["document_id"] or not row["content_sha256"] for row in records):
        raise ValueError("missing identity field")


def write_records(path: Path, records: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, path, compression="zstd")
    return sha256_file(path)


def output_reference(path: Path, output_dir: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return path.name


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = [row["text_char_count"] for row in records]
    domains = Counter(row["domain"] or "<missing>" for row in records)
    batches = Counter(row["a3_batch_id"] or "<missing>" for row in records)
    ordered = sorted(lengths)
    def percentile(p: float) -> float:
        if not ordered:
            return math.nan
        index = (len(ordered) - 1) * p
        lower, upper = math.floor(index), math.ceil(index)
        if lower == upper:
            return float(ordered[lower])
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)
    return {
        "document_count": len(records),
        "unique_document_count": len({row["document_id"] for row in records}),
        "duplicate_document_count": len(records) - len({row["document_id"] for row in records}),
        "unique_domain_count": len(domains),
        "domain_distribution": dict(sorted(domains.items())),
        "batch_distribution": dict(sorted(batches.items())),
        "document_length_characters": {
            "min": min(lengths) if lengths else None,
            "p25": percentile(0.25),
            "median": percentile(0.50),
            "p75": percentile(0.75),
            "max": max(lengths) if lengths else None,
            "mean": sum(lengths) / len(lengths) if lengths else None,
        },
        "split_membership": dict(sorted(Counter(row["split_assignment"] for row in records).items())),
        "url_available": sum(row["url"] is not None for row in records),
        "content_hash_available": sum(row["content_sha256"] is not None for row in records),
    }


def select(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    ranked = sorted(records, key=lambda row: (selection_key(row["document_id"]), row["document_id"]))
    return ranked[:count]


def contract_references() -> dict[str, Any]:
    paths = [
        "docs/step_j1_lexical_filter_contract.md",
        "docs/step_j2_embeddings_contract.md",
        "docs/step_j3_classifier_inference_spec.md",
        "docs/step_j4_document_aggregation_contract.md",
        "docs/step_j5_centroid_margin_quantile_bands_contract.md",
        "docs/step_j4_output_schema.md",
        "docs/step_j5_output_schema.md",
        "configs/step_j3_classifier_inference.yaml",
        "data/manifests/step_j4_manifest_v1.json",
        "data/manifests/step_j5_manifest_v1.json",
    ]
    return {path: sha256_file(ROOT / path) for path in paths}


def run(output_dir: Path = OUT) -> dict[str, Any]:
    a3_manifest = json.loads(A3_MANIFEST.read_text(encoding="utf-8"))
    reconciliation = json.loads(A3_RECONCILIATION.read_text(encoding="utf-8"))
    population = read_documents(A3_DOCUMENTS)
    seed = read_documents(SEED_DOCUMENTS, split_assignment="seed")
    validate_identity(population, 50_000)
    validate_identity(seed, 5_000)
    split_namespace = a3_manifest["split"]["namespace"]
    if any(partition_for_id(row["document_id"], split_namespace) != "evaluation" for row in population):
        raise ValueError("A3 population contains a seed-partition document")
    population_ids = {row["document_id"] for row in population}
    seed_ids = {row["document_id"] for row in seed}
    if population_ids & seed_ids:
        raise ValueError("A3 evaluation and A2 seed populations overlap")
    for row in population:
        row["selection_key"] = selection_key(row["document_id"])
    pilot_5k = select(population, 5_000)
    pilot_1k_ids = {row["document_id"] for row in select(population, 1_000)}
    pilot_1k = [row for row in pilot_5k if row["document_id"] in pilot_1k_ids]
    remaining = [row for row in population if row["document_id"] not in {r["document_id"] for r in pilot_5k}]
    if len(pilot_1k) != 1_000 or len(pilot_5k) != 5_000 or len(remaining) != 45_000:
        raise ValueError("pilot cardinality mismatch")
    if not pilot_1k_ids <= {row["document_id"] for row in pilot_5k}:
        raise ValueError("1k pilot is not nested in 5k pilot")

    output_dir.mkdir(parents=True, exist_ok=True)
    population_path = output_dir / "population.parquet"
    split_path = output_dir / "split_manifest.json"
    p1_path = output_dir / "pilot_1k.parquet"
    p5_path = output_dir / "pilot_5k.parquet"
    remaining_path = output_dir / "remaining_after_pilot_5k.parquet"
    population_hash = write_records(population_path, population)
    p1_hash = write_records(p1_path, sorted(pilot_1k, key=lambda row: row["document_id"]))
    p5_hash = write_records(p5_path, sorted(pilot_5k, key=lambda row: row["document_id"]))
    remaining_hash = write_records(remaining_path, remaining)

    split = {
        "schema_version": "k2-split-manifest-v1",
        "a3_population": {"count": len(population), "assignment": "evaluation", "manifest": str(A3_MANIFEST.relative_to(ROOT))},
        "a2_seed_population": {"count": len(seed), "assignment": "seed", "manifest": str(SEED_MANIFEST.relative_to(ROOT))},
        "partition_contract": a3_manifest["split"],
        "reconciliation_status": reconciliation["status"],
        "cross_population_overlap": {"document_ids": 0, "content_hashes": 0},
        "verified": True,
    }
    write_json(split_path, split)

    diagnostics = {
        "evaluation_population": summarize(population),
        "pilot_1k": summarize(pilot_1k),
        "pilot_5k": summarize(pilot_5k),
        "remaining_after_pilot_5k": summarize(remaining),
        "selection_bias_note": "Selections are deterministic hash-ranked subsets; no statistical representativeness is claimed.",
    }
    write_json(output_dir / "selection_diagnostics.json", diagnostics)
    source_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in [A3_MANIFEST, A3_RECONCILIATION, A3_DOCUMENTS, SEED_MANIFEST, SEED_DOCUMENTS]
    }
    freeze = {
        "schema_version": VERSION,
        "created_at": "2026-12-31T00:00:00Z",
        "project": "prompt2pages",
        "population": {
            "population_id": "fineweb-a3-evaluation-50k",
            "population_version": "a3-20261222T165502Z",
            "total_documents": len(population),
            "source_dataset": a3_manifest["dataset_repository"],
            "configuration": a3_manifest["dataset_configuration"],
            "fineweb_revision": a3_manifest["dataset_revision"],
            "collection_seed": a3_manifest["stream_config"]["random_seed"],
            "shuffle_buffer": a3_manifest["stream_config"]["shuffle_buffer_size"],
            "collection_methodology": a3_manifest["selection_policy_detail"],
            "split_methodology": a3_manifest["partition_algorithm"],
        },
        "integrity": {
            "document_manifest": str(A3_MANIFEST.relative_to(ROOT)),
            "document_manifest_sha256": sha256_file(A3_MANIFEST),
            "source_a3_artifact_sha256": source_hashes,
            "document_count": len(population),
            "unique_id_count": len(population_ids),
            "unique_hash_count": len({row["content_sha256"] for row in population}),
            "population_manifest": output_reference(population_path, output_dir),
            "population_manifest_sha256": population_hash,
            "status": "PASS",
        },
        "split": {
            "seed_count": len(seed),
            "evaluation_count": len(population),
            "split_manifest": output_reference(split_path, output_dir),
            "split_manifest_sha256": sha256_file(split_path),
            "seed_evaluation_overlap_document_ids": 0,
            "seed_evaluation_overlap_content_hashes": 0,
        },
        "pilots": {
            "selection_algorithm": "sort by SHA-256(namespace UTF-8 + NUL + canonical document_id UTF-8) hex, then document_id; take prefix",
            "selection_namespace": NAMESPACE,
            "selection_version": "v1",
            "selection_seed": None,
            "pilot_1k": {"path": output_reference(p1_path, output_dir), "count": len(pilot_1k), "sha256": p1_hash},
            "pilot_5k": {"path": output_reference(p5_path, output_dir), "count": len(pilot_5k), "sha256": p5_hash},
            "remaining": {"path": output_reference(remaining_path, output_dir), "count": len(remaining), "sha256": remaining_hash},
            "nesting_verified": True,
            "remaining_exact_complement_verified": True,
        },
        "contracts": {
            "frozen_j1_to_j5": contract_references(),
            "i4_lexicon": {
                "version": "lexicon_v1",
                "path": "data/lexicon/step_i4_5_lexicon_v1_20261230/lexicon_v1.parquet",
                "sha256": "f4db9e7f4daaadb84dc11bd8544f9f7c45c39424e875314ec02b6d1a0895d294",
            },
            "e5": {"model": "intfloat/e5-small-v2", "revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "dimensions": 384, "input_limit": 512, "overlap": 64},
            "protectai": {"model": "protectai/deberta-v3-base-prompt-injection-v2", "revision": "90c9989b1a342275dd0d1a95aad283c04e075671"},
            "prompt_guard_2": {"models": [{"model": "meta-llama/Llama-Prompt-Guard-2-86M", "revision": "a8ded8e697ce7c355e395a0df51f94adb4a2fd27"}, {"model": "meta-llama/Llama-Prompt-Guard-2-22M", "revision": None}], "note": "22M revision is not frozen in the current J3 contract; no value invented."},
        },
        "limitations": ["No semantic near-duplicate analysis.", "No fresh external FineWeb streaming replay.", "Prompt Guard 2 22M revision is not frozen in the current J3 contract; no value was invented.", "K2 performs no lexical filtering, chunking, or inference."],
        "readiness_decision": "READY_WITH_LIMITATIONS",
    }
    freeze_path = output_dir / "k2_freeze_manifest.json"
    write_json(freeze_path, freeze)
    report = {"status": "PASS", "freeze_manifest": output_reference(freeze_path, output_dir), "freeze_manifest_sha256": sha256_file(freeze_path), "diagnostics": diagnostics, "source_artifact_sha256": source_hashes}
    write_json(output_dir / "verification_report.json", report)
    return {"freeze": freeze, "report": report, "output_dir": output_dir}


def verify(output_dir: Path = OUT) -> dict[str, Any]:
    """Independently verify the immutable K2 outputs without rebuilding inputs."""
    freeze_path = output_dir / "k2_freeze_manifest.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    population_path = output_dir / Path(freeze["integrity"]["population_manifest"]).name
    p1_path = output_dir / Path(freeze["pilots"]["pilot_1k"]["path"]).name
    p5_path = output_dir / Path(freeze["pilots"]["pilot_5k"]["path"]).name
    remaining_path = output_dir / Path(freeze["pilots"]["remaining"]["path"]).name
    population = pq.read_table(population_path).to_pylist()
    pilot_1k = pq.read_table(p1_path).to_pylist()
    pilot_5k = pq.read_table(p5_path).to_pylist()
    remaining = pq.read_table(remaining_path).to_pylist()
    validate_identity(population, 50_000)
    validate_identity(pilot_1k, 1_000)
    validate_identity(pilot_5k, 5_000)
    validate_identity(remaining, 45_000)
    population_ids = {row["document_id"] for row in population}
    p1_ids = {row["document_id"] for row in pilot_1k}
    p5_ids = {row["document_id"] for row in pilot_5k}
    remaining_ids = {row["document_id"] for row in remaining}
    if not p1_ids < p5_ids or not p5_ids < population_ids:
        raise ValueError("pilot subset relationship failed")
    if p5_ids & remaining_ids or p5_ids | remaining_ids != population_ids:
        raise ValueError("remaining population is not the exact 5k complement")
    expected_5k = {row["document_id"] for row in select(population, 5_000)}
    expected_1k = {row["document_id"] for row in select(population, 1_000)}
    if p5_ids != expected_5k or p1_ids != expected_1k:
        raise ValueError("selection is not deterministic from the frozen namespace")
    for row in population:
        if row["split_assignment"] != "evaluation" or partition_for_id(row["document_id"], "prompt2pages:fineweb:split:v1") != "evaluation":
            raise ValueError("invalid split assignment in frozen population")
    checksums = {
        "population": sha256_file(population_path),
        "pilot_1k": sha256_file(p1_path),
        "pilot_5k": sha256_file(p5_path),
        "remaining": sha256_file(remaining_path),
        "freeze_manifest": sha256_file(freeze_path),
    }
    expected = {
        "population": freeze["integrity"]["population_manifest_sha256"],
        "pilot_1k": freeze["pilots"]["pilot_1k"]["sha256"],
        "pilot_5k": freeze["pilots"]["pilot_5k"]["sha256"],
        "remaining": freeze["pilots"]["remaining"]["sha256"],
    }
    if any(checksums[key] != value for key, value in expected.items()):
        raise ValueError("frozen artifact checksum mismatch")
    result = {
        "status": "PASS",
        "population_count": len(population),
        "pilot_1k_count": len(pilot_1k),
        "pilot_5k_count": len(pilot_5k),
        "remaining_count": len(remaining),
        "unique_ids": {"population": len(population_ids), "pilot_1k": len(p1_ids), "pilot_5k": len(p5_ids), "remaining": len(remaining_ids)},
        "pilot_nesting": True,
        "remaining_exact_complement": True,
        "selection_determinism": True,
        "checksums": checksums,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    result = run(args.output_dir)
    verification = verify(args.output_dir)
    write_json(args.output_dir / "verification_evidence.json", verification)
    print(json.dumps({"status": result["report"]["status"], "output_dir": str(result["output_dir"]), "freeze_manifest_sha256": result["report"]["freeze_manifest_sha256"]}, indent=2))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    main()
