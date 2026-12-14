import pytest

from scripts.p3_compare import full_pipeline as pipeline


def test_waiting_and_failure():
    assert not pipeline.ready({})
    assert not pipeline.ready({"state":"merging"})
    with pytest.raises(RuntimeError):
        pipeline.ready({"state":"incomplete"})
    good = dict(state="complete_with_unavailable", published=True, output_sha256="abcd",
                total_meetings=3, unavailable_ids=["11"], parsed_meetings=2, downloaded_meetings=2)
    assert pipeline.ready(good)
    for k,v in [("published",False),("errors",["bad"]),("output_sha256",""),
                ("parsed_meetings",1),("unavailable_ids",[])]:
        with pytest.raises(ValueError):
            pipeline.ready({**good,k:v})


def test_resume_matches_code_settings_and_output(tmp_path,monkeypatch):
    source = tmp_path/"data/speeches.jsonl.gz"
    source.parent.mkdir()
    source.write_bytes(b"data")
    state = tmp_path/"upstream.json"
    pipeline.write(state,dict(state="complete", published=True, total_meetings=1,
                              output_sha256=pipeline.sha(source), parsed_meetings=1, downloaded_meetings=1))
    monkeypatch.setattr(pipeline,"UPSTREAM",state)
    monkeypatch.setattr(pipeline,"ROOT",tmp_path)
    monkeypatch.setattr(pipeline,"WORK",tmp_path/"work")
    monkeypatch.setattr(pipeline,"HERE",tmp_path)
    monkeypatch.setattr(pipeline,"keep_awake",lambda:None)
    monkeypatch.setattr(pipeline,"dependencies",lambda stage:[])
    a,b = tmp_path/"a",tmp_path/"b"
    for name in ["one","two"]:
        (tmp_path/f"injection_{name}.py").write_text("version 1")
    monkeypatch.setattr(pipeline,"stages",lambda d:[("first","one",[],[a]),("second","two",[d],[b])])
    calls=[]
    def mock_run(cmd,**options):
        assert "--full" in cmd and options["check"] and options["env"]["HF_HUB_OFFLINE"]=="1"
        f = a if cmd[2].endswith("one.py") else b
        f.write_text("pass")
        calls.append(f)
    monkeypatch.setattr(pipeline.subprocess,"run",mock_run)
    pipeline.run()
    pipeline.run()
    assert calls == [a,b]
    b.write_text("changed")
    pipeline.run()
    pipeline.run(device="cuda")
    assert calls == [a,b,b,b]
    (tmp_path/"injection_one.py").write_text("version 2")
    pipeline.run(device="cuda")
    assert calls == [a,b,b,b,a,b]
    assert pipeline.read(pipeline.WORK/"pipeline.json")["state"] == "complete"
    source.write_bytes(b"mismatch")
    with pytest.raises(ValueError, match="checksum"):
        pipeline.run()
    assert pipeline.read(pipeline.WORK/"pipeline.json")["state"] == "failed"
