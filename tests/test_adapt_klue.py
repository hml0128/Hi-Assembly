"""Only synthetic speeches, token IDs and a scalar CPU model. No checkpoints."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare import adapt_klue as adapt  # noqa: E402

EMPTY_PILOTS = {2017: {}, 2022: {}}


def speech(text, conf=40793):
    return {"conf": conf, "date": "2016-10-14", "text": text}


def test_seeded_disjoint_split_uses_only_eligible_speeches():
    rows = [speech(f"{i} 여당 야당 " + "가" * 100) for i in range(400)]
    rows.extend([speech("너무 짧음"), speech("책임" + "나" * 100), speech("다" * 100, conf="1"), rows[0]])
    train, held, eligible = adapt.split_speeches(rows, EMPTY_PILOTS)
    assert (len(train), len(held), eligible) == (256, 64, 400)
    assert len(set(train + held)) == 320
    assert all("〈여야〉" in t and "책임" not in t for t in train + held)
    assert (train, held, eligible) == adapt.split_speeches(reversed(rows), EMPTY_PILOTS)


def test_small_sample_deduplicates_party_variants_after_masking():
    rows = [speech(party + "   " + "가" * 100) for party in ("새누리당", "더불어민주당")]
    with pytest.raises(ValueError, match="separate"):
        adapt.split_speeches(rows, EMPTY_PILOTS)
    train, held, n = adapt.split_speeches(rows + [speech("없" * 100)], EMPTY_PILOTS)
    assert (len(train), len(held), n) == (1, 1, 2)
    assert "〈정당〉 " + "가" * 100 in train + held


@pytest.mark.parametrize("year", [2017, 2022])
def test_overlap_aborts_before_reading_training_rows(year):
    with pytest.raises(ValueError, match=str(year)):
        adapt.split_speeches([], {**EMPTY_PILOTS, year: {"40793": 100}})


def test_unexpected_year_is_rejected():
    with pytest.raises(ValueError, match="date"):
        adapt.split_speeches([{**speech("가" * 100), "date": "2017-01-01"}], EMPTY_PILOTS)


@pytest.fixture(scope="module")
def torch_cpu():
    return pytest.importorskip("torch")


def test_mask_draw_is_fixed_and_excludes_specials_and_padding(torch_cpu):
    torch = torch_cpu

    class Tokenizer:
        all_special_ids = [0, 1, 2, 3, 4]
        mask_token_id = 4

        def __len__(self):
            return 1000

        def __call__(self, texts, **kw):
            assert kw["max_length"] == 96 and kw["truncation"]
            ids = torch.tensor([[1, 3] + [10] * 90 + [2, 0, 0, 0]] * len(texts))
            return {"input_ids": ids, "attention_mask": ids.ne(0).long()}

    fake = ["synthetic"] * 256
    one, stats = adapt.masked_inputs(fake, Tokenizer(), 123)
    two, _ = adapt.masked_inputs(fake, Tokenizer(), 123)
    assert all(torch.equal(value, two[k]) for k, value in one.items())
    labels, inputs = one["labels"], one["input_ids"]
    assert stats["tokens"] == 90 * len(fake)
    assert 0.13 < stats["masked_tokens"] / stats["tokens"] < 0.17
    assert (labels[:, [0, 1, -4, -3, -2, -1]] == -100).all()
    assert (labels != -100).any(dim=1).all()
    changed = inputs[labels != -100]
    assert (changed >= 4).all()
    assert 0.76 < (changed == 4).float().mean() < 0.84
    assert 0.07 < (changed == 10).float().mean() < 0.13


def test_accumulation_matches_token_weighted_batch_and_eval_does_not_update(torch_cpu):
    torch = torch_cpu

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, input_ids, attention_mask, labels):
            assert input_ids.device.type == "cpu"
            assert self.training == torch.is_grad_enabled()
            return SimpleNamespace(loss=(self.p - labels[labels != -100].float()).square().mean())

    labels = torch.tensor([[1, -100], [3, 4], [1, -100], [5, -100], [2, 3]])
    data = {"input_ids": labels.clamp_min(0), "attention_mask": labels.ne(-100), "labels": labels}
    outputs = []
    for micro in [1, 2, 4]:
        model = Toy()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loss, steps = adapt.run_epoch(model, data, "cpu", micro, optimizer)
        assert steps == 2 and model.p.grad is None
        weight = model.p.item()
        held_loss, steps = adapt.run_epoch(model, data, "cpu", micro)
        assert steps == 0 and model.p.item() == weight
        outputs.append((loss, weight, held_loss))
    for output in outputs[1:]:
        assert output == pytest.approx(outputs[0])
