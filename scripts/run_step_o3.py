"""Run the Step O3 final audit and freeze."""

from pathlib import Path

from prompt2pages.data.step_o3_freeze import audit_step_o3

ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    print(audit_step_o3(ROOT, ROOT / "outputs/step_o3_freeze_v1"))
