"""Create a comparison report from preserved v3/v4 regression case JSON files."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "data/processed/seed_step_d/seed-step-d-qwen-r3-diagnostic-20261225/regression_cases.json"
V4 = ROOT / "data/processed/seed_step_d/seed-step-d-qwen-r4-20261225/regression_cases.json"
OUT = ROOT / "data/processed/seed_step_d/seed-step-d-qwen-r4-20261225/v4_regression_comparison.md"


def metrics(rows: list[dict]) -> dict[str, float | int]:
    human = [row for row in rows if row["kind"] == "human_audit"]
    synthetic = [row for row in rows if row["kind"] == "synthetic"]
    positives = [row for row in human if row["expected"] == "possibly_relevant"]
    negatives = [row for row in human if row["expected"] == "clearly_unrelated"]
    return {
        "human_accuracy": sum(row["expected"] == row["predicted"] for row in human) / len(human),
        "positive_recall": sum(row["predicted"] == "possibly_relevant" for row in positives) / len(positives),
        "negative_specificity": sum(row["predicted"] == "clearly_unrelated" for row in negatives) / len(negatives),
        "synthetic_accuracy": sum(row["expected"] == row["predicted"] for row in synthetic) / len(synthetic),
        "human_correct": sum(row["expected"] == row["predicted"] for row in human),
        "synthetic_correct": sum(row["expected"] == row["predicted"] for row in synthetic),
    }


def main() -> None:
    v3 = json.loads(V3.read_text(encoding="utf-8"))
    v4 = json.loads(V4.read_text(encoding="utf-8"))
    m3, m4 = metrics(v3), metrics(v4)
    lines = [
        "# Step D v4 controlled regression comparison", "",
        "This report compares the same 16 strict human-labelled cases and 10 synthetic cases under prompt v3 and v4. The four context-dependent and ten unlabeled audit rows are excluded from strict scoring.", "",
        "## Model availability", "",
        "Only `qwen2.5:7b` was an approved local Qwen model and it was the only local Qwen model available. The local `glm-5.3-flash:cloud` model was not substituted because it is not Qwen and is not an approved Step D model.", "",
        "Model: `qwen2.5:7b`; digest: `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`; quantization: `Q4_K_M`; runtime: Ollama; temperature: `0.0`; seed: `20261225`.", "",
        "## Metrics", "", "| Configuration | Human accuracy | Positive recall | Negative specificity | Synthetic accuracy |", "|---|---:|---:|---:|---:|",
        f"| v3 | {m3['human_accuracy']:.2%} ({m3['human_correct']}/16) | {m3['positive_recall']:.2%} | {m3['negative_specificity']:.2%} | {m3['synthetic_accuracy']:.2%} ({m3['synthetic_correct']}/10) |",
        f"| v4 | {m4['human_accuracy']:.2%} ({m4['human_correct']}/16) | {m4['positive_recall']:.2%} | {m4['negative_specificity']:.2%} | {m4['synthetic_accuracy']:.2%} ({m4['synthetic_correct']}/10) |",
        "", "## v4 remaining errors", "",
    ]
    for row in v4:
        if row["expected"] != row["predicted"]:
            lines.extend([
                f"### `{row['case_id']}` ({row['kind']})",
                f"- Expected: `{row['expected']}`; predicted: `{row['predicted']}`; confidence: `{row['confidence']}`.",
                f"- Diagnosis: {row['diagnosis']}.",
                "- Raw response is preserved in [`regression_cases.json`](./regression_cases.json).",
                "",
            ])
    lines += [
        "## Gate", "", "**FAIL**. v4 does not satisfy the required gate: strict human cases and synthetic cases do not all pass, and unresolved false positives and one false negative remain. No full Step D run was executed.", "",
        "The regression suite is a development check, not an independent evaluation dataset. Human labels remain the reference standard.", "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
