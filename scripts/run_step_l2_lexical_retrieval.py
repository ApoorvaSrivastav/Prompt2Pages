"""Build L2 once or independently verify a published run."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prompt2pages.data import step_l2_lexical_retrieval as l2
from prompt2pages.data.step_l2_verification import verify, verify_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=l2.OUTPUT)
    args = parser.parse_args()
    out = args.output
    path = out / "manifest.json"
    if args.verify:
        manifest = l2.read(path)
        if "verification" not in manifest:
            raise ValueError("Unpublished manifest")
        print(json.dumps(verify(out, manifest), sort_keys=True))
        return
    manifest = l2.build(out)
    receipts = []
    for i in (1, 2):
        receipts.append(verify(out, manifest))
        print(i, json.dumps(receipts[-1], sort_keys=True), flush=True)
    if receipts[0] != receipts[1]:
        raise ValueError("Non-deterministic verification")
    manifest["verification"] = receipts
    report = out / "verification_report.md"
    with report.open("x") as stream:
        stream.write("# Step L2 — candidate retrieval only\n\n")
        stream.write(
            "Both runs independently checked source text hashes, K2 identity and provenance, J1 scores and entry IDs, both decisions, ordered partitions, tiers and checksums.\n\n"
        )
        for i, result in enumerate(receipts, 1):
            stream.write(f"- Run {i}: {json.dumps(result, sort_keys=True)}\n")
        stream.write(
            "\nCounts: " + json.dumps(manifest["counts"], sort_keys=True) + "\n\n"
        )
        stream.write(
            "Use active_candidate for v2; stage1_pass remains historical v1. A zero-hit rejection cannot be recovered by later stages. Precision and recall are unmeasured.\n\nRecheck: `python scripts/run_step_l2_lexical_retrieval.py --verify`\n"
        )
    manifest["outputs_sha256"][report.name] = l2.sha256_file(report)
    verify_manifest(out, manifest)
    l2.write(path, manifest)


if __name__ == "__main__":
    main()
