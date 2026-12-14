"""No model files or network. The fake hidden states run on the CPU only."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare import injection_lm as lm  # noqa: E402


class FakeTokenizer:
    unk_token_id = -1

    def __call__(self, texts, **kwargs):
        assert kwargs["return_offsets_mapping"] and not kwargs["truncation"]
        data = {"input_ids": [], "offset_mapping": []}
        for s in texts:
            data["input_ids"].append([0] + [10+i for i in range(len(s))] + [2])
            offsets = [(0, 0)] + [(i, i+1) for i in range(len(s))] + [(0, 0)]
            data["offset_mapping"].append(offsets)
        return data


def row(i, before="", after=""):
    return dict(id=i, text=before+"경제"+after, start=len(before),
                end=len(before)+2, word="경제")


def test_targeted_alignment_and_variable_lengths():
    data, audit = lm.prepare([row(0), row(1, "경제와 ", "를 비교")], FakeTokenizer())
    assert [e.id for e in data] == [1, 0]
    assert data[0].positions == (5, 6)
    assert data[1].positions == (1, 2)
    assert audit == dict(n=2, offset_verified=2, target_contains_unk=0, cropped=0,
                         target_subwords={2: 2})


@pytest.mark.parametrize("before,after", [(0, 600), (300, 300), (600, 0)])
def test_crop_preserves_specials_and_both_target_pieces(before, after):
    r = row(0, "가"*before, "나"*after)
    (e,), audit = lm.prepare([r], FakeTokenizer())
    assert audit["cropped"] == 1
    assert len(e.ids) == 512
    assert e.ids[0] == 0 and e.ids[-1] == 2
    assert list(e.ids[list(e.positions)]) == [before+10, before+11]
    assert 0 < e.positions[0] < e.positions[1] < 511
    if before == after:
        assert e.positions == (255, 256)


@pytest.mark.parametrize("bad", [[], [row(1)], [row(0),row(0)], [dict(row(0), start=1)]])
def test_reject_invalid_stream(bad):
    with pytest.raises(ValueError):
        lm.prepare(bad, FakeTokenizer())


def test_reject_partial_subword_coverage():
    with pytest.raises(ValueError, match="span"):
        lm._example(row(0), [0, 13, 2], [(0, 0), (1, 2), (0, 0)])


def test_tokens_bounded():
    data, _ = lm.prepare((row(i, after="나"*510) for i in range(50)), FakeTokenizer())
    batches = list(lm._batches(data, 24))
    assert sum(map(len, batches)) == 50
    assert all(len(b) * len(b[0].ids) <= lm.TOKEN_BUDGET for b in batches)


def test_pool_last_four_layers_at_correct_indices_and_restore_order(tmp_path):
    torch = pytest.importorskip("torch")

    class FakeEncoder:
        def __call__(self, *, input_ids, attention_mask, output_hidden_states):
            assert output_hidden_states and torch.is_inference_mode_enabled()
            assert input_ids.device.type == "cpu"
            assert torch.equal(attention_mask, input_ids.ne(1).long())
            layers = [torch.stack([input_ids, torch.full_like(input_ids, level)], dim=-1)
                      for level in [150, 30, 1, 2, 3, 4]]
            return SimpleNamespace(hidden_states=layers)

    data, _ = lm.prepare([row(0), row(1, "가나다"), row(2, "가")], FakeTokenizer())
    target = tmp_path / "matrix.npy"
    lm.write_matrix(target, data, FakeEncoder(), pad=1, device="cpu", dim=2)
    moved = target.replace(tmp_path / "published.npy")
    m = np.load(moved, mmap_mode="r")
    assert m.dtype == np.float32 and m.shape == (3, 2)
    expected = np.array([[10.5, 2.5], [13.5, 2.5], [11.5, 2.5]])
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(m, expected, atol=1e-6)
    del m
