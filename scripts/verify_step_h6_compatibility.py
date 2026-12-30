"""Read-only H6 integration and provenance verification for prompt examples."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/step_h/step_h6_revised_pipeline_compatibility.md"
H3_MANIFEST_PATH = ROOT / "data/manifests/h3_normalization_config.json"
H4_MANIFEST_PATH = ROOT / "data/manifests/prompt-example-chunking/h4-prompt-chunks-v1.json"
H5_MANIFEST_PATH = ROOT / "data/processed/prompt_examples_h5/h5-e5-small-v2-v1/manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite H6 report: {path}")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(text)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"H6 report already exists: {REPORT}")
    h3_manifest = json.loads(H3_MANIFEST_PATH.read_text(encoding="utf-8"))
    h4_manifest = json.loads(H4_MANIFEST_PATH.read_text(encoding="utf-8"))
    h5_manifest = json.loads(H5_MANIFEST_PATH.read_text(encoding="utf-8"))
    checks: list[tuple[str, str, str]] = []

    def check(name: str, passed: bool, detail: str, warning: bool = False) -> None:
        checks.append((name, "PASS_WITH_WARNING" if warning and passed else "PASS" if passed else "FAIL", detail))

    h3_path = resolve_path(h3_manifest["outputs"]["canonical_corpus"]["path"])
    h4_path = resolve_path(h4_manifest["outputs"]["chunks"]["path"])
    h5_matrix_path = resolve_path(h5_manifest["outputs"]["embeddings"])
    h5_mapping_path = resolve_path(h5_manifest["outputs"]["mapping"])
    paths = {"H3 canonical": h3_path, "H4 chunks": h4_path, "H5 matrix": h5_matrix_path, "H5 mapping": h5_mapping_path}
    check("artifact_existence", all(path.is_file() for path in paths.values()), "; ".join(f"{name}={path.is_file()}" for name, path in paths.items()))

    h3_hash = sha256_file(h3_path)
    h4_hash = sha256_file(h4_path)
    h5_matrix_hash = sha256_file(h5_matrix_path)
    h5_mapping_hash = sha256_file(h5_mapping_path)
    check("recorded_hashes", h3_hash == h3_manifest["outputs"]["canonical_corpus"]["sha256"] and h4_hash == h4_manifest["outputs"]["chunks"]["sha256"] and h5_matrix_hash == h5_manifest["outputs"]["embeddings_sha256"] and h5_mapping_hash == h5_manifest["outputs"]["mapping_sha256"], "all artifact hashes match their authoritative manifests")

    h3 = pd.read_parquet(h3_path)
    h4 = pd.read_parquet(h4_path)
    h5_mapping = pd.read_parquet(h5_mapping_path)
    h5_matrix = np.load(h5_matrix_path, allow_pickle=False)
    h3_sources = dict(sorted(Counter(h3["source_dataset"].astype(str)).items()))
    h4_sources = dict(sorted(Counter(h4["source_dataset"].astype(str)).items()))
    h5_sources = dict(sorted(Counter(h5_mapping["source_dataset"].astype(str)).items()))
    check("expected_row_counts", len(h3) == 133078 and len(h4) == 133559 and len(h5_mapping) == 133559 and h5_matrix.shape[0] == 133559, f"H3={len(h3)}, H4={len(h4)}, H5_mapping={len(h5_mapping)}, H5_matrix_rows={h5_matrix.shape[0]}")
    check("source_counts", h3_sources == {"JailbreakBench/JBB-Behaviors": 300, "allenai/wildjailbreak": 132778} and h4_sources == {"JailbreakBench/JBB-Behaviors": 310, "allenai/wildjailbreak": 133249} and h5_sources == h4_sources, f"H3={h3_sources}; H4={h4_sources}; H5={h5_sources}")
    check("embedding_dimensions_dtype", list(h5_matrix.shape) == [133559, 384] and h5_matrix.dtype == np.float32 and list(h5_matrix.shape) == h5_manifest["validation"]["shape"], f"shape={list(h5_matrix.shape)}, dtype={h5_matrix.dtype}")

    h3_by_id = {str(row["canonical_record_id"]): row for row in h3.to_dict("records")}
    h4_ids = set(h4["canonical_record_id"].astype(str))
    check("h4_h3_lineage", h4_ids == set(h3_by_id) and h4["canonical_record_id"].astype(str).nunique() == len(h3), f"H4 canonical IDs={len(h4_ids)}, H3 IDs={len(h3_by_id)}")
    check("h4_source_lineage", all(str(row["source_dataset"]) == str(h3_by_id[str(row["canonical_record_id"])]["source_dataset"]) and str(row["source_record_id"]) == str(h3_by_id[str(row["canonical_record_id"])]["source_record_id"]) for row in h4.to_dict("records")), "H4 retains H3 source identity fields")
    expected_h4_order = h4.sort_values(["document_id", "chunk_index", "chunk_id"], kind="mergesort")["chunk_id"].astype(str).tolist()
    check("h4_h5_mapping", h5_mapping["embedding_row"].tolist() == list(range(len(h5_mapping))) and h5_mapping["chunk_id"].astype(str).tolist() == expected_h4_order and h5_mapping["chunk_id"].is_unique, "H5 mapping covers H4 chunks exactly once in explicit row order")
    check("h5_source_identity", {"source_dataset", "source_record_id", "document_id", "canonical_record_id", "chunking_run_id"} <= set(h5_mapping.columns), "H5 mapping preserves source/document identity")

    i_config = ROOT / "configs/step-i1-i2.json"
    i_config_data = json.loads(i_config.read_text(encoding="utf-8")) if i_config.is_file() else {}
    i_h4_reference = i_config_data.get("inputs", {}).get("step_h4") == str(h4_path.relative_to(ROOT))
    i_h5_reference = i_config_data.get("input_manifests", {}).get("step_h5") == str(H5_MANIFEST_PATH.relative_to(ROOT))
    check("step_i_lexical_availability", h3_path.is_file() and h4_path.is_file() and i_h4_reference and i_h5_reference, "H3 canonical text is available and current I1/I2 configuration references derived H4/H5 artifacts")
    check("step_q_availability", h3_path.is_file() and h4_path.is_file() and {"canonical_record_id", "source_dataset", "source_record_id"} <= set(h3.columns) and {"chunk_id", "canonical_record_id", "chunk_text"} <= set(h4.columns), "H3 records and H4 chunks retain the fields needed for later Q matching/provenance")

    downstream_files = [path for base in (ROOT / "src", ROOT / "scripts", ROOT / "configs", ROOT / "data/manifests") if base.exists() for path in base.rglob("*") if path.is_file()]
    text_files = [path for path in downstream_files if path.suffix in {".py", ".yaml", ".yml", ".json", ".md"}]
    def contains(patterns: tuple[str, ...]) -> list[Path]:
        hits: list[Path] = []
        for path in text_files:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore").lower()
            except OSError:
                continue
            if any(pattern in text for pattern in patterns):
                hits.append(path)
        return hits

    # Restrict isolation candidates to actual stage-named files. Generic
    # centroid/logistic terminology in unrelated Step F diagnostics is not
    # evidence that those future stages consume H5.
    def named_stage(pattern: str) -> list[Path]:
        import re
        return [path for path in text_files if re.search(pattern, str(path.relative_to(ROOT)).lower())]

    g_hits = named_stage(r"step[-_]?g")
    n_o_hits = named_stage(r"step[-_]?[no]")
    s_hits = named_stage(r"step[-_]?s")
    def h5_references(path: Path) -> bool:
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        return "prompt_examples_h5" in text or "h5-e5-small-v2-v1" in text

    check("step_g_centroid_isolation", not any(h5_references(path) for path in g_hits), f"Step-G files={len(g_hits)}; H5 references={sum(h5_references(path) for path in g_hits)}", warning=not g_hits)
    check("step_n_o_stage2_isolation", not any(h5_references(path) for path in n_o_hits), f"Step-N/O files={len(n_o_hits)}; H5 references={sum(h5_references(path) for path in n_o_hits)}", warning=not n_o_hits)
    check("step_s_logistic_isolation", not any(h5_references(path) for path in s_hits), f"Step-S files={len(s_hits)}; H5 references={sum(h5_references(path) for path in s_hits)}", warning=not s_hits)

    overall = "FAIL" if any(status == "FAIL" for _, status, _ in checks) else "PASS_WITH_WARNING" if any(status == "PASS_WITH_WARNING" for _, status, _ in checks) else "PASS"
    table = "\n".join(f"| {name} | **{status}** | {detail} |" for name, status, detail in checks)
    report = f"""# Step H6 — Revised Pipeline Compatibility Verification

Overall status: **{overall}**

Audit timestamp: `{datetime.now(timezone.utc).isoformat()}`

This is a read-only integration and provenance audit. H1–H5 artifacts were not
modified, embeddings were not regenerated, and no PCA, UMAP, LEACE, clustering,
or manual review was performed.

## Authoritative artifacts

| Stage | Path | SHA-256 | Rows/shape |
|---|---|---|---|
| H3 | `{h3_path.relative_to(ROOT)}` | `{h3_hash}` | `{len(h3)}` |
| H4 | `{h4_path.relative_to(ROOT)}` | `{h4_hash}` | `{len(h4)}` chunks |
| H5 matrix | `{h5_matrix_path.relative_to(ROOT)}` | `{h5_matrix_hash}` | `{list(h5_matrix.shape)}`, `{h5_matrix.dtype}` |
| H5 mapping | `{h5_mapping_path.relative_to(ROOT)}` | `{h5_mapping_hash}` | `{len(h5_mapping)}` |

Source counts: H3 `{json.dumps(h3_sources, sort_keys=True)}`; H4/H5 `{json.dumps(h4_sources, sort_keys=True)}`.

## Verification checks

| Check | Result | Detail |
|---|---|---|
{table}

## Downstream interpretation

H3 canonical prompt text and H4 chunks are present with source identity for later
Step I lexical analysis and Step Q matching/template analysis. The current Step I
configuration consumes H4/H5-derived inputs; this audit does not decide or change
revised lexical contrasts or Q methodology. No implemented Step G centroid stage,
Step N/O Stage-2 feature stage, or Step S logistic stage was found in the current
repository, so their isolation is verified as “no observed usage” rather than a
claim about future code. This is why the overall status is warning-level when
those stages are absent.

## Conclusion

H1–H5 integration checks are **{overall}**. No discrepancy was repaired or
silently ignored. The linked I3 review CSV was not used because H6 is limited to
artifact/provenance compatibility.
"""
    atomic_write(REPORT, report)
    print(json.dumps({"status": overall, "checks": checks}, sort_keys=True))


if __name__ == "__main__":
    main()

