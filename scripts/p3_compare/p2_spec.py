"""Export the team's frozen P2 words, frequency checks and party mapping.

The two JSON files under docs/ are sufficient for analysis. Regeneration
requires the pinned team commit in local Git object storage. This script does
not fetch anything or read speeches. In particular, the F2 counts below are
the team's published frequency gate, not new model outputs.
"""
from __future__ import annotations

from collections import Counter
import csv
import io
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
SOURCE = "e88545337fd0588d91c699020e84685e513e25ab"
GROUP_COUNTS = {"status": 5, "identity": 12, "identity_security": 6, "control": 4, "random": 30}
CELL_NAMES = tuple(f"{flip}|{camp}|{period}"
                   for flip in ("F1", "F2") for period in ("pre", "post") for camp in ("con", "dem"))


def read_source(path: str) -> str:
    data = subprocess.check_output(["git", "show", f"{SOURCE}:{path}"], cwd=ROOT)
    return data.decode("utf-8-sig")


def _cells(term, row):
    cells = row["cells"]
    if set(cells) != set(CELL_NAMES):
        raise ValueError(f"Wrong gate cells for {term}")
    clean = {}
    for key in CELL_NAMES:
        usage, speakers = cells[key]["usages"], cells[key]["speakers"]
        if (type(usage) is not int or type(speakers) is not int or
                not 20 <= speakers <= usage or usage < 50):
            raise ValueError(f"Invalid counts for {term} in {key}")
        clean[key] = {"usages": usage, "speakers": speakers}
    core = all(d["usages"] >= 100 and d["speakers"] >= 30 for d in clean.values())
    if row["pass"] is not True or row["core"] is not core:
        raise ValueError(f"Inconsistent gate flags for {term}")
    return clean


def make_spec(source):
    if source["tiers"] != {"analysis": [20, 50], "core": [30, 100]}:
        raise ValueError("Unexpected gate thresholds")
    words = []
    concepts, controls, random = source["selected"], source["named_controls_pass"], source["random_controls"]
    terms = concepts + controls + random
    if len(set(terms)) != len(terms) or any(not isinstance(t, str) or not t.strip() for t in terms):
        raise ValueError("Duplicate or empty term")
    for term in concepts + controls:
        row = source["gate"][term]
        group = row["class"]
        if ((term in controls) != (group == "control") or
                (term in concepts and (term in source["core"]) != row["core"])):
            raise ValueError(f"Unexpected group or core membership for {term}")
        words.append(dict(term=term, group=group, core=row["core"], cells=_cells(term, row)))
    # Only the names of sampled controls were published. Missing counts are
    # not zero counts, and none is a member of the core concept set.
    words.extend(dict(term=t, group="random", core=False, cells={}) for t in random)
    if (Counter(w["group"] for w in words) != GROUP_COUNTS or len(source["core"]) != 18
            or not set(source["core"]).issubset(concepts) or len(set(source["core"])) != 18):
        raise ValueError("Unexpected group sizes or core concepts")
    return {"source": SOURCE, "words": words}


def make_parties(text):
    result = {}
    for row in csv.DictReader(io.StringIO(text, newline="")):
        party = row["party"]
        if not party or not party.strip() or party in result:
            raise ValueError("Empty or duplicate party")
        if row["camp"] not in {"con", "dem", "other"} or row["camp_wide"] not in {
                "con", "pro", "third", "none"}:
            raise ValueError(f"Invalid camp for {party}")
        result[party] = {"camp": row["camp"], "camp_wide": row["camp_wide"]}
    if not result:
        raise ValueError("Empty party map")
    return result


def main():
    spec = make_spec(json.loads(read_source("results/concept_gate.json")))
    parties = make_parties(read_source("data/party_lineage.csv"))
    if len(parties) != 41:
        raise ValueError("Expected 41 party labels")
    for name, data in (("p2_spec", spec), ("p2_parties", parties)):
        path = ROOT / "docs" / (name + ".json")
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8", newline="\n")
        print(path.name, len(data.get("words", data)))


if __name__ == "__main__":
    main()
