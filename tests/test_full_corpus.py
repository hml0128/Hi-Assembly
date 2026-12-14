"""No network and no access to the project's live crawl files."""
import csv
import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare import full_corpus as fc


def manifest(root, ids):
    for d in ("data/raw", "data/api", "logs"):
        (root / d).mkdir(parents=True, exist_ok=True)
    with (root / "data/api/meetings.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["CONFER_NUM", "DAE", "DATE", "CLASS", "COMM"])
        for cid in ids:
            w.writerow([cid, "21", "2022-05-10", "본회의", "본회의"])


def write_raw(root, cid, speech="발언"):
    page = "".join(
        f'<div id="spk_{i}" class="item0 speaker left" data-mem_id="{i}" '
        f'data-name="이름" data-pos="{role}"><div class="talk">{speech} {i}</div></div>'
        for i, role in enumerate(["의원", "장관"]))
    (root / f"data/raw/{cid}.html.gz").write_bytes(gzip.compress(page.encode()))


def test_incomplete_html_inside_valid_gzip(tmp_path):
    manifest(tmp_path, ["10"])
    write_raw(tmp_path, "10")
    raw = tmp_path/"data/raw/10.html.gz"
    raw.write_bytes(gzip.compress(b"<html>" + gzip.decompress(raw.read_bytes())))
    done(tmp_path, n=1)
    state = fc.run(tmp_path)
    assert state["parse_failures"] == {"10":"truncated HTML"}
    assert not state["published"]


def test_truncated_response_is_retried(monkeypatch):
    from scripts.p1_collect import crawl_minutes
    import io
    page = b'<html><div id="spk_0">' + b"x"*3000
    responses = iter([page, page+b"</div></html>\r\n"])
    monkeypatch.setattr(crawl_minutes.urllib.request,"urlopen", lambda *a,**kw: io.BytesIO(next(responses)))
    monkeypatch.setattr(crawl_minutes.time,"sleep", lambda seconds: None)
    assert crawl_minutes.fetch("42", retries=2).strip().endswith(b"</html>")


def done(root, n=2, fail="", encoding="utf-8", saved=0):
    failed = len(fail.splitlines())
    (root / "logs/crawl_failed.txt").write_text(fail, encoding="utf-8")
    todo = n - saved
    lines = (f"{n} meetings, {saved} already saved, {todo} left, fetching {todo} now\n"
             f"DONE ok={todo-failed} fail={failed} raw=0.0 MB in 0.01 h (failed IDs: logs/crawl_failed.txt)\n")
    (root / "logs/full_crawl_latest.log").write_text(lines, encoding=encoding)


def test_resume_and_publish_only_when_crawl_finishes(tmp_path, monkeypatch):
    root = tmp_path
    manifest(root, ["20", "10"])
    write_raw(root, "20", "두번째")
    (root / "data/raw/10.html.gz.part").write_bytes(b"in progress")
    final = root / "data/speeches.jsonl.gz"
    calls = []
    original = fc.parse

    def counted(page):
        calls.append(page)
        return original(page)

    monkeypatch.setattr(fc, "parse", counted)
    s = fc.run(root)
    assert s["state"] == "waiting_for_done" and not s["published"]
    assert s["downloaded_meetings"] == 1 and s["missing_ids"] == ["10"]
    assert (root / "dataset/full_corpus/chunks/20.jsonl.gz").is_file()
    write_raw(root, "10", "첫번째")
    s = fc.run(root)
    assert s["parsed_meetings"] == 2 and not final.exists()
    done(root, encoding="utf-16", saved=1)
    with fc.single_instance(root / "data/raw/.crawl.lock"):
        s = fc.run(root)
        assert s["state"] == "collecting" and not final.exists()
    s = fc.run(root)
    assert s["published"] and s["state"] == "complete"
    assert (s["member_speeches"], s["speeches"]) == (2, 4)
    assert json.loads((root / "results/full_corpus/status.json").read_text("utf-8")) == s
    with gzip.open(final, "rt", encoding="utf-8") as f:
        rows = list(map(json.loads, f))
    assert [(r["conf"], r["seq"]) for r in rows] == [("10",0), ("10",1), ("20",0), ("20",1)]
    assert rows[0]["text"] == "첫번째 0"
    assert set(rows[0]) == {"conf", "seq", "dae", "date", "kind", "comm",
                             "mem_id", "pos", "text", "name", "cls", "photo"}
    before = fc.stamp(final)
    assert fc.run(root)["output_sha256"] == s["output_sha256"]
    assert fc.stamp(final) == before and len(calls) == 2


def test_follow_advances_with_crawler(tmp_path, monkeypatch):
    manifest(tmp_path, ["1", "2"])
    write_raw(tmp_path, "1")

    def finish(interval):
        assert interval == 5
        write_raw(tmp_path, "2")
        done(tmp_path)

    monkeypatch.setattr(fc.time, "sleep", finish)
    assert fc.run(tmp_path, follow=True, interval=5)["state"] == "complete"


@pytest.mark.parametrize("failure,allowed", [
    ("2\tHTTPError: HTTP Error 400: Bad Request", True),
    ("2\tHTTPError: HTTP Error 404: Not Found", True),
    ("2\tHTTPError: HTTP Error 503: Service Unavailable", False),
    ("2\tConnectionError: timeout", False),
    ("3\tHTTPError: HTTP Error 400: Bad Request", False),
    ("2\tHTTPError: HTTP Error 400\n2\tHTTPError: HTTP Error 400", False),
    ("", False),
])
def test_require_exact_coverage(tmp_path, failure, allowed):
    manifest(tmp_path, ["1", "2"])
    write_raw(tmp_path, "1")
    done(tmp_path, fail=failure)
    s = fc.run(tmp_path)
    assert s["state"] == ("complete_with_unavailable" if allowed else "incomplete")
    assert s["published"] == allowed
    assert (tmp_path / "data/speeches.jsonl.gz").exists() == allowed


@pytest.mark.parametrize("problem", ["duplicate", "zero", "bad_gzip", "empty", "interrupted",
                                     "missing_failures", "unknown_destination", "changed_chunk"])
def test_preserve_unrecognized_files_and_reject_partial_data(tmp_path, problem):
    root = tmp_path
    manifest(root, ["1", "2"] + (["1"] if problem == "duplicate" else []))
    write_raw(root, "1")
    write_raw(root, "2")
    done(root)
    raw = root / "data/raw/1.html.gz"
    dst = root / "data/speeches.jsonl.gz"
    if problem == "zero":
        raw.write_bytes(b"")
    elif problem == "bad_gzip":
        raw.write_bytes(b"bad")
    elif problem == "empty":
        raw.write_bytes(gzip.compress(b"<html></html>"))
    elif problem == "interrupted":
        path = root / "logs/full_crawl_latest.log"
        path.write_text(path.read_text().replace("DONE", "interrupted; rerun to resume\nDONE"))
    elif problem == "missing_failures":
        (root / "logs/crawl_failed.txt").unlink()
    elif problem == "unknown_destination":
        dst.write_bytes(b"other")
    elif problem == "changed_chunk":
        with fc.single_instance(root / "data/raw/.crawl.lock"):
            fc.run(root)
        (root / "dataset/full_corpus/chunks/1.jsonl.gz").write_bytes(b"edited")
    s = fc.run(root)
    assert s["state"] == "incomplete" and not s["published"]
    assert s["errors"]
    if problem == "duplicate":
        assert s["duplicate_ids"] == ["1"]
    if problem in {"empty", "zero"}:
        assert s["empty_ids"] == ["1"]
    if problem == "unknown_destination":
        assert dst.read_bytes() == b"other"
    else:
        assert not dst.exists()
