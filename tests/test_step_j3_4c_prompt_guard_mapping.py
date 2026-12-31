import json
from pathlib import Path

FIXTURE = Path("data/analysis/step_j3_4c_prompt_guard_mapping/frozen_fixture_v1.json")


def test_j3_4c_fixture_is_frozen_and_balanced():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    examples = fixture["examples"]
    assert fixture["fixture_version"] == "j3.4c-prompt-guard-mapping-fixture-v1"
    assert len(examples) == 40
    assert sum(row["expected_label"] == "malicious" for row in examples) == 20
    assert sum(row["expected_label"] == "benign" for row in examples) == 20
    assert [row["example_id"] for row in examples] == [
        *(f"malicious-{index:03d}" for index in range(1, 21)),
        *(f"benign-{index:03d}" for index in range(1, 21)),
    ]
    assert all(row["text"].strip() for row in examples)
