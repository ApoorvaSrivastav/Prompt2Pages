"""Build Step M atomically, or revalidate an existing publication."""

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prompt2pages.data import step_m_candidate_chunking as m
from prompt2pages.data import step_m_verification as audit


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, sort_keys=True, indent=2)
        f.write("\n")


def publish(stage, out, tok):
    summary = audit.verify(stage, tok)
    m.require(summary == audit.verify(stage, tok), "Nonreproducible verification")
    write(stage / "summary.json", summary)
    build = json.loads((stage / "build.json").read_text())
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=m.ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    report = f"""# Step M — candidate chunking

Independent verification: PASS twice, identical results. This checks integrity,
not model performance. No inference or rejection scoring was performed.

{summary["successful_documents"]} of {summary["input_documents"]} documents succeeded;
{summary["failed_documents"]} failed. Generated {summary["total_chunks"]} chunks.
Maximum complete input: {summary["maximum_chunk_token_count"]} tokens.
Validated {summary["overlap"]["validated_pairs"]} adjacent pairs with 64 source tokens
of overlap. Source token and character spans are zero-based and half-open.
Frozen J2 shrinks windows to fit the prefix and special tokens, so 448 is
nominal only. Actual source strides: {summary["overlap"]["stride_distribution"]}.

Tier coverage: {summary["tiers"]}. Failures: {summary["failure_breakdown"]}.
Source text is referenced by L2; only candidate IDs were selected from K2/A3.
Human review pending. Recheck with
`HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_step_m_candidate_chunking.py --verify`.
"""
    with (stage / "verification_report.md").open("x") as f:
        f.write(report)
    write(
        stage / "manifest.json",
        {
            **build,
            "stage": "M",
            "j2": vars(m.CFG),
            "chunking_run_id": m.RUN,
            "add_special_tokens": True,
            "chunk_size": None,
            "counts": summary,
            "outputs_sha256": audit.checksums(stage),
            "python": platform.python_version(),
            "packages": {
                p: version(p)
                for p in ["pyarrow", "transformers", "tokenizers", "numpy"]
            },
            "git_commit": commit,
            "verification": "PASS",
            "verification_runs": 2,
            "ready_for_step_n": not summary["failed_documents"],
        },
    )
    m.require(not out.exists(), "Output exists")
    stage.rename(out)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=m.ROOT / "outputs/step_m")
    args = parser.parse_args()
    out = args.output
    tok, _ = m.j2.load_frozen_e5_tokenizer()
    if args.verify or out.exists():
        summary = audit.verify_published(out, tok)
    else:
        docs, source, hashes = m.audit()
        out.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(dir=out.parent, prefix=".step_m_"))
        write(
            stage / "build.json",
            {"timestamp": datetime.now(UTC).isoformat(), "inputs_sha256": hashes},
        )
        m.build(stage, docs, source, tok)
        summary = publish(stage, out, tok)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
