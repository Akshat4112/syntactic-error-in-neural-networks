import csv
import json

import pytest

from syntaxbench.artifacts import digest
from syntaxbench.cli import main
from syntaxbench.human_report import make_fictional_study, write_report


def test_fixture_cli_report_counts_reproducibility_privacy(tmp_path, capsys):
    root, repeat = tmp_path / "report", tmp_path / "repeat"
    main(["human-fixture", "--output", str(root), "--seed", "7"])
    assert capsys.readouterr().out.strip() == str(root)
    study, predictor = make_fictional_study()
    write_report(repeat, study, predictor, seed=7)
    for name in ("human-report.json", "metrics.csv", "summary.md", "receipt.json"):
        assert digest(root / name) == digest(repeat / name)
        content = (root / name).read_text()
        assert "fixture-person-0" not in content
        assert "fixture-item-0" not in content
        assert "the pilot beside the gate" not in content
    payload = json.loads((root / "human-report.json").read_text())
    receipt = json.loads((root / "receipt.json").read_text())
    assert payload["scope"] == "fictional-fixture"
    assert payload["data_use_status"] == "fictional-only; original human study blocked"
    assert payload["counts"] == {"items": 36, "trials": 360, "participant_paradigm_keys": 15, "groups": 6}
    assert payload["alignment"]["unique_model_inputs"] == 12
    assert payload["analysis"]["multiplicity_family_size"] > 0
    for name, value in receipt["files"].items():
        assert value == digest(root / name)
    with (root / "metrics.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == len(payload["groups"]) == 6
    for group, row in zip(payload["groups"], table):
        assert group["trials"] == int(row["trials"]) == sum(group["rt"]["reason_counts"].values())
        assert group["items"] == int(row["items"])
        assert group["human"]["answered"] == int(row["human_answered"])
        assert group["human"]["correct"] == int(row["human_correct"])
        assert group["human"]["protocol_excluded"] + group["human"]["answered"] + group["human"]["missing_response"] == 60
        if group["rt"]["status"] == "not-applicable":
            assert group["rt"]["median_ms"] is None
            assert group["rt"]["reason_counts"]["not-applicable"] == 60
        else:
            assert group["rt"]["median_ms"] > 0
            assert group["rt"]["reason_counts"]["invalid"] == 1
            assert group["rt"]["reason_counts"]["out-of-range"] == 1
        for association in group["associations"]:
            if association["p_permutation"] is not None:
                assert association["p_holm"] >= association["p_permutation"]
    assert "Synthetic engineering fixture only" in (root / "summary.md").read_text()


def test_report_refuses_historical_output_path(tmp_path):
    study, predictor = make_fictional_study()
    output = tmp_path / "human_behavior_data" / "fictional-report"
    with pytest.raises(PermissionError):
        write_report(output, study, predictor, bootstrap_draws=25, permutations=25)
    assert not output.exists()
