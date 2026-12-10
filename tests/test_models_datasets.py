import math
from pathlib import Path

import pytest
import torch

import connect
from connect import datasets, losses


# ------------------------------------------------------------------ PMSP builder

def test_pmsp_structure():
    net = connect.models.pmsp()
    assert {name: g.size for name, g in net.groups.items()} == {'orthography': 105, 'hidden': 100, 'phonology': 61}
    assert set(net.projections) == {'orthography->hidden', 'hidden->phonology', 'phonology->hidden',
                                    'phonology->phonology'}
    assert net.groups['phonology'].integrate == 'net' and net.groups['hidden'].integrate == 'net'
    assert net.dt == 0.2


def test_pmsp_units_start_at_initial_activation():
    net = connect.models.pmsp(hidden=10, graphemes=5, phonemes=4, initial=0.2)
    for p in net.parameters():
        torch.nn.init.zeros_(p)  # no input at all: the units relax from 0.2 towards 0.5
    trace = net(inputs={'orthography': torch.zeros(1, 5)}, ticks=1)
    expected = torch.sigmoid(torch.tensor(0.8 * math.log(0.2 / 0.8)))
    torch.testing.assert_close(trace['phonology'], expected.expand(1, 1, 4))


def test_pmsp_cleanup():
    net = connect.models.pmsp(cleanup=20)
    assert net.groups['cleanup'].size == 20
    assert {'phonology->cleanup', 'cleanup->phonology'} <= set(net.projections)


# ------------------------------------------------------------------ loss weights

def test_loss_weight_scales_examples():
    output = torch.tensor([[0.2], [0.6]])
    target = torch.tensor([[0.0], [1.0]])
    assert losses.mse(output, target, weight=torch.tensor([1.0, 0.0])).item() == pytest.approx(0.04 / 2)
    assert losses.mse(output, target, weight=torch.ones(2)).item() == pytest.approx(losses.mse(output, target).item())
    with pytest.raises(ValueError, match='one number per example'):
        losses.mse(output, target, weight=torch.ones(3))


# ------------------------------------------------------------------ PMSP materials

EXAMPLE = """# writeSMexamples -orth nsyl -phon nsyl

# 0 ab Ab 0.5 #
0 1 #a
0 0 1 #b
,
1 #A
0 1 #b
;
"""


def test_parse_examples():
    g, p = ['?'] * 5, ['?'] * 3
    old = datasets.N_GRAPHEMES, datasets.N_PHONEMES
    datasets.N_GRAPHEMES, datasets.N_PHONEMES = 5, 3
    try:
        ws = datasets._parse_examples(EXAMPLE, g, p)
    finally:
        datasets.N_GRAPHEMES, datasets.N_PHONEMES = old
    assert ws.words == ['ab'] and ws.pronunciations == ['Ab'] and ws.types == ['#']
    assert ws.orthography.tolist() == [[0, 1, 0, 0, 1]]
    assert ws.phonology.tolist() == [[1, 0, 1]]
    assert g == ['?', 'a', '?', '?', 'b'] and p == ['A', '?', 'b']


CACHE = Path.home() / '.cache' / 'connect'


@pytest.mark.skipif(not (CACHE / 'pmsp' / Path(datasets.PMSP_URL).name).exists(),
                    reason='PMSP archive not downloaded (run connect.datasets.load_pmsp() once)')
def test_load_pmsp():
    d = datasets.load_pmsp(CACHE, download=False)
    assert (len(d.words), len(d.taraban), len(d.glushko), len(d.besner), len(d.surface)) == (2998, 192, 86, 160, 252)
    assert d.words.orthography.shape == (2998, 105) and d.words.phonology.shape == (2998, 61)
    for ws in (d.words, d.taraban, d.glushko, d.besner, d.surface):  # the unit coding gives back every pronunciation
        assert d.pronounce(ws.phonology) == ws.pronunciations
    assert d.words.words[:3] == ['ace', 'ache', 'act']
    # PMSP's response rule: the most active vowel is read however weak, and only one vowel is read
    pint = d.words.phonology[d.words.words.index('pint')].clone()
    vowels = slice(d.phoneme_labels.index('a'), d.phoneme_labels.index('Y') + 1)
    pint[vowels] = 0.1
    pint[d.phoneme_labels.index('I')] = 0.3          # the correct vowel, below threshold but the most active
    assert d.pronounce(pint) == ['pInt']
    pint[d.phoneme_labels.index('i')] = 0.9          # a stronger competitor wins, and only one vowel is read
    pint[d.phoneme_labels.index('I')] = 0.8
    assert d.pronounce(pint) == ['pint']


# ------------------------------------------------------------------ hub and spokes

def test_hub_and_spokes_structure():
    net = connect.models.hub_and_spokes({'visual': 5, 'name': 3}, hub=4)
    assert {name: g.size for name, g in net.groups.items()} == {'hub': 4, 'visual': 5, 'name': 3}
    assert set(net.projections) == {'visual->hub', 'hub->visual', 'name->hub', 'hub->name', 'hub->hub'}
    assert all(g.integrate == 'activation' for g in net.groups.values())
    net = connect.models.hub_and_spokes({'visual': 5}, hub=4, hub_recurrent=False)
    assert 'hub->hub' not in net.projections
    with pytest.raises(ValueError, match="hub's name"):
        connect.models.hub_and_spokes({'hub': 3})


def test_hub_and_spokes_clamp_then_release():
    # a spoke clamped for the first ticks and then released (NaN) runs freely afterwards
    net = connect.models.hub_and_spokes({'visual': 2, 'name': 2}, hub=3)
    clamp = torch.full((1, 6, 2), float('nan'))
    clamp[:, :3] = 1.0
    trace = net(inputs={'visual': clamp}, ticks=6)
    assert torch.equal(trace['visual'][:, :3], torch.ones(1, 3, 2))
    assert (trace['visual'][:, 3:] < 1).all()


def test_unit_weight_scales_units():
    output = torch.tensor([[0.2, 0.6]])
    target = torch.tensor([[0.0, 1.0]])
    assert losses.mse(output, target, unit_weight=torch.tensor([1.0, 0.0])).item() == pytest.approx(0.04 / 2)
    both = losses.bce(output, target, weight=torch.tensor([2.0]), unit_weight=torch.tensor([0.5, 0.5]))
    assert both.item() == pytest.approx(losses.bce(output, target).item())
    seq = torch.rand(3, 4, 2)  # (batch, ticks, units): a per-unit weight broadcasts over batch and ticks
    w = torch.tensor([1.0, 3.0])
    expected = ((seq - 0.5) ** 2 * w).mean()
    assert losses.mse(seq, torch.full((3, 4, 2), 0.5), unit_weight=w).item() == pytest.approx(expected.item())
    with pytest.raises(ValueError, match='does not broadcast'):
        losses.mse(seq, torch.zeros(3, 4, 2), unit_weight=torch.ones(3))
