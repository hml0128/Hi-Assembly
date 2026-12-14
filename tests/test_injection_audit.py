"""Small, fully synthetic panels. No model, corpus, or network required."""
import csv
import math

import pytest

from scripts.p3_compare.injection_audit import audit, digest
from scripts.p3_compare.injection_corpus import save, write_records


def fixture():
    sources, docs, jobs, scores = [], [], [], []
    targets = ("사업", "예산", "지원", "정책")

    def group(target, camp, donor=None):
        ids = []
        for k in range(20 if not donor else 10):
            i = len(docs)
            uid = f"1:{i}"
            suffix = f"을 살펴봅시다 {i}"
            stratum = "x" if k < 12 else "y"
            sources.append(dict(id=uid, camp=camp, stratum=stratum, text=(donor or target)+suffix))
            docs.append(dict(id=i, source=uid, stratum=stratum, word=target, text=target+suffix,
                             start=0, end=len(target), index=0, tokens=[target, "살펴보"]))
            ids.append(i)
        return ids

    for seed, target in enumerate(targets):
        job = dict(target=target, seed=seed, A=group(target, "democratic"),
                   B=group(target, "conservative"))
        for tier, donor, rank in (("near", "세금", 11), ("random", "은행권", 51)):
            job[tier] = dict(donor=donor, rank=rank, contexts=group(target, "conservative", donor))
            for p, k, r in zip((.05, .10, .20, .35, .50), (1, 2, 4, 7, 10), (1, 1, 2, 4, 6)):
                for cond, removed in (("positive", 0), ("C1", 0), ("C2", k), ("C3", r)):
                    scores.append(dict(seed=seed, tier=tier, p=p, target=target, donor=donor, rank=rank,
                        condition=cond, original_n=20, actual_n=20-removed,
                        replaced=k if cond == "positive" else 0, tr=.4, ppmi=.3,
                        freq=math.log(20 / (20-removed)), base_prt=.3, base_apd=.4,
                        tuned_prt=.1, tuned_apd=.2))
        jobs.append(job)
    return sources, docs, jobs, scores


def run(tmp_path, sources, docs, jobs, scores):
    work, out = tmp_path / "data", tmp_path / "result"
    write_records(work / "sentences.jsonl.gz", sources)
    write_records(work / "contexts.jsonl.gz", docs)
    save(work / "panel.json", {"jobs": jobs})
    save(out / "sampling.json", dict(per_camp=20, levels=[.05, .10, .20, .35, .50],
         eligible_nouns=100, by_seed={str(s): 1 for s in range(4)}, verified_swaps=80,
         n_contexts=240, unique_test_targets=3, dev_targets=["사업"]))
    save(out / "lm.json", dict(n=240, offset_verified=240,
                              source_sha256=digest(work / "contexts.jsonl.gz")))
    with (out / "scores.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    result = audit(work, out)
    public = (out / "audit.json").read_text(encoding="utf-8")
    assert "살펴봅시다" not in public and "사업" not in public
    return result


def test_aggregate_counts(tmp_path):
    r = run(tmp_path, *fixture())
    assert r["ok"]
    assert r["unchanged_natural_contexts"] == 160
    assert r["single_swap_contexts"] == 80
    assert r["c3_removed_histogram"]["test"][.35] == {4: 3}
    assert r["c3_removed_histogram"]["dev"][.05] == {1: 1}
    assert r["score_rows"] == r["expected_score_rows"] == 160


@pytest.mark.parametrize("change,reason", [
    (lambda s,d,j,r: d[0].update(text=d[0]["text"] + "!"), "source_mismatch"),
    (lambda s,d,j,r: d[40].update(text=d[40]["text"] + "!"), "source_mismatch"),
    (lambda s,d,j,r: s[40].update(camp="democratic"), "source_mismatch"),
    (lambda s,d,j,r: s.pop(), "missing_source"),
    (lambda s,d,j,r: d[40].update(start=1), "target_span"),
    (lambda s,d,j,r: j[0]["A"].pop(), "group_size"),
    (lambda s,d,j,r: j[1].update(target="사업"), "development_test_overlap"),
    (lambda s,d,j,r: j[0]["near"].update(rank=51), "donor_rank"),
    (lambda s,d,j,r: j[0]["random"].update(rank=50), "donor_rank"),
    (lambda s,d,j,r: r.pop(), "incomplete_scores"),
    (lambda s,d,j,r: r.append(r[0]), "duplicate_score"),
    (lambda s,d,j,r: r[0].update(replaced=0), "score_counts"),
    (lambda s,d,j,r: r[3].update(actual_n=18), "score_counts"),
    (lambda s,d,j,r: r[0].update(tr="nan"), "nonfinite_score"),
    (lambda s,d,j,r: r[0].update(tr="살펴봅시다"), "ValueError"),
    (lambda s,d,j,r: r[1].update(ppmi=.9), "inconsistent_control"),
    (lambda s,d,j,r: r[2].update(freq=0), "frequency_score"),
])
def test_failed_check(tmp_path, change, reason):
    data = fixture()
    change(*data)
    result = run(tmp_path, *data)
    assert not result["ok"] and result["error"] == reason
