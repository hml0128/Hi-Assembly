"""The standalone page may embed the blind stimuli and nothing from the key."""
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare import rate_pairs as form  # noqa: E402


def write_sample(tmp_path, text="절차가 【공정】하다", ids=("P00001", "P00002"), extra=()):
    path = tmp_path / "blind_pairs.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*form.PUBLIC, *form.RATINGS, *extra])
        for pid in ids:
            writer.writerow([pid, text, "절차가 【공정】하지 않다", "4", "", "", "",
                             "이전평가자비공개답변", "", *(["비공개"] * len(extra))])
    return path


def test_cli_only_embeds_public_values_and_escapes_stimuli(tmp_path):
    attack = '</script><script>alert("X")</script>&\n<img onerror=x>【공정】__DIGEST__'
    path = write_sample(tmp_path, attack)
    (tmp_path / "private_key.csv").write_text("secret_role_123", encoding="utf-8")
    dest = tmp_path / "output" / "form.html"
    form.main(["--input", str(path), "--out", str(dest)])
    html = dest.read_text(encoding="utf-8")
    assert "secret_role_123" not in html and "이전평가자비공개답변" not in html
    assert "alert(\"X\")</script>" not in html and "<img" not in html
    assert "innerHTML" not in html and "fetch(" not in html
    assert "default-src 'none'" in html and "국회사무처 국회회의록시스템" in html
    payload = re.search(r'type="application/json">(.*?)</script>', html, re.S).group(1)
    pair = json.loads(payload)[0]
    assert set(pair) == set(form.PUBLIC) and pair["text_A"] == attack


def test_set_identity_is_stable_and_bound_to_text(tmp_path):
    def key(text):
        page = form.render(write_sample(tmp_path, text))
        return re.search(r"const digest = '([0-9a-f]{64})'", page).group(1)
    assert key("문장1") == key("문장1") != key("문장2")


@pytest.mark.parametrize("params", [{"ids": ()}, {"ids": ("P001", "P001")}, {"text": " "},
                                     {"extra": ("camp_A",)}, {"ids": ("=unsafe",)}])
def test_reject_nonblind_or_unusable_input(tmp_path, params):
    with pytest.raises(ValueError):
        form.render(write_sample(tmp_path, **params))


def test_no_source_overwrite(tmp_path):
    p = write_sample(tmp_path)
    before = p.read_bytes()
    with pytest.raises(SystemExit):
        form.main(["--input", str(p), "--out", str(p)])
    assert p.read_bytes() == before


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js unavailable")
def test_js_roundtrip_foreign_set_and_csv(tmp_path):
    html = form.render(write_sample(tmp_path))
    js = html.split("<script>")[1].split("</script>")[0]
    payload = re.search(r'type="application/json">(.*?)</script>', html, re.S).group(1)
    # In-memory DOM stub for checking logic without a browser or any real speech data.
    stub = r"""
const assert=require("node:assert/strict"), elements={};
function node(){return {append(){}, replaceChildren(){}, scrollIntoView(){}, focus(){}, setAttribute(){},
  classList:{toggle(){}}}}
const document={getElementById(id){return elements[id]??=node()},createElement:node,
  createTextNode:node,addEventListener(){},querySelectorAll(){return []}};
const localStorage={setItem(){},getItem(){return null}};
document.getElementById('pairs').textContent=JSON.stringify(PAYLOAD);
""".replace("PAYLOAD", payload)
    checks = r'''
assert.equal(displayText('…가림〕A〔…'),'…〔가림〕A〔가림〕…');
assert.equal(displayText('…〔가림〕A〔가림〕…'),'…〔가림〕A〔가림〕…');
Object.assign(answers[0],{meaning_0_4:'0',same_topic:'같은 분야 다른 안건',stance_A:'혼합',
  stance_B:'반대',criterion_A:'=1+1',criterion_B:'조건, "내용"'});
move(1);
assert.equal(el('bar').value,1);
const saved=snapshot();
answers[0].stance_A='찬성';
restore(saved);
assert.equal(answers[0].stance_A,'혼합');
assert.throws(()=>restore(saved.replace(digest,'other')));
assert.throws(()=>restore(saved.replace('혼합','bad')));
assert.equal(snapshot(),saved);
let csv;
download=content=>{csv=content};
el('export').onclick();
assert.ok(csv.startsWith('\ufeff"pair_id","meaning_0_4"'));
assert.ok(csv.includes('"\u0027=1+1"') && csv.includes('"조건, ""내용"""'));
'''
    subprocess.run([shutil.which("node"), "-"], input=stub + js + checks, check=True,
                   encoding="utf-8", timeout=10)
