"""Check the committed snapshots without requiring the upstream Git objects."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare import p2_spec


def load(name):
    return json.loads((p2_spec.ROOT / "docs" / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture
def gate():
    source = {"tiers": {"analysis": [20, 50], "core": [30, 100]}, "gate": {},
              "selected": [], "core": [], "named_controls_pass": [], "random_controls": []}
    for row in load("p2_spec")["words"]:
        term = row["term"]
        if row["group"] == "random":
            source["random_controls"].append(term)
            continue
        if row["group"] == "control":
            source["named_controls_pass"].append(term)
        else:
            source["selected"].append(term)
            if row["core"]:
                source["core"].append(term)
        source["gate"][term] = {"cells": row["cells"], "core": row["core"],
                                "class": row["group"], "pass": True}
    return source


def test_word_snapshot(gate):
    assert p2_spec.make_spec(gate) == load("p2_spec")
    assert [w["term"] for w in load("p2_spec")["words"] if w["group"] == "status"] == [
        "책임", "민생", "견제", "협치", "정쟁"]
    assert gate["gate"]["책임"]["cells"]["F1|con|pre"] == {"speakers": 124, "usages": 1869}
    assert gate["named_controls_pass"] == ["예산", "도로", "교육", "통계"]
    assert len(gate["random_controls"]) == 30


@pytest.mark.parametrize("field,value", [
    ("speakers", 19), ("usages", 49), ("usages", 1869.0), ("speakers", 1900),
    ("speakers", 29),  # contradicts the published core flag
])
def test_inconsistent_counts_rejected(gate, field, value):
    gate["gate"]["책임"]["cells"]["F1|con|pre"][field] = value
    with pytest.raises(ValueError):
        p2_spec.make_spec(gate)


def test_missing_cell_rejected(gate):
    gate["gate"]["공정"]["cells"].pop("F1|dem|post")
    with pytest.raises(ValueError, match="gate cells"):
        p2_spec.make_spec(gate)


def test_random_control_must_be_disjoint(gate):
    gate["random_controls"][0] = "도로"
    with pytest.raises(ValueError, match="Duplicate"):
        p2_spec.make_spec(gate)


def test_party_snapshot_and_camp_mapping():
    parties = load("p2_parties")
    assert len(parties) == 41
    assert parties["더불어민주당"] == {"camp": "dem", "camp_wide": "pro"}
    assert parties["국민의힘"] == {"camp": "con", "camp_wide": "con"}
    assert parties["바른정당"] == {"camp": "other", "camp_wide": "con"}
    assert p2_spec.make_parties("party,camp,camp_wide,note\r\n가,other,third,ignored\r\n") == {
        "가": {"camp": "other", "camp_wide": "third"}}


@pytest.mark.parametrize("row", ["가,other,dem", "가,pro,pro", ",con,con", "가,con,con\n가,dem,pro", ""])
def test_invalid_party(row):
    with pytest.raises(ValueError):
        p2_spec.make_parties("party,camp,camp_wide\n" + row)


def test_source_fixed_utf8(monkeypatch):
    def check(cmd, cwd):
        assert cmd == ["git", "show", p2_spec.SOURCE + ":data/party_lineage.csv"]
        assert cwd == p2_spec.ROOT
        return "정당".encode("utf-8-sig")

    monkeypatch.setattr(p2_spec.subprocess, "check_output", check)
    assert p2_spec.read_source("data/party_lineage.csv") == "정당"
