import pytest
import torch

import connect
from connect import damage, losses


def small_net(seed=0):
    torch.manual_seed(seed)
    net = connect.models.hub_and_spokes({'visual': 6, 'name': 4}, hub=8, dt=0.2)
    return net


X = torch.rand(3, 6).round()


def run(net, **kwargs):
    with torch.no_grad():
        return net(inputs={'visual': X}, ticks=6, **kwargs)


def test_remove_units_silences_them_and_undo_restores_exactly():
    net = small_net()
    intact = run(net)
    lesion = damage.remove_units(net, 'hub', proportion=0.5, seed=1)
    assert len(lesion.details) == 4 and net.lesions == [lesion]
    damaged = run(net)
    assert (damaged['hub'][:, :, lesion.details] == 0).all()
    alive = [u for u in range(8) if u not in lesion.details]
    assert (damaged['hub'][:, :, alive] != 0).all()
    assert not torch.allclose(damaged['name'], intact['name'])
    lesion.undo()
    assert net.lesions == [] and not lesion.active
    assert torch.equal(run(net)['name'], intact['name'])
    lesion.undo()  # undoing twice does nothing


def test_removed_input_units_stay_silent_when_clamped():
    net = small_net()
    with damage.remove_units(net, 'visual', units=[0, 1]):
        trace = net(inputs={'visual': torch.ones(2, 6)}, ticks=3)
    assert (trace['visual'][:, :, :2] == 0).all() and (trace['visual'][:, :, 2:] == 1).all()


def test_remove_units_with_async_updating():
    net = small_net()
    with damage.remove_units(net, 'hub', units=[3]):
        trace = run(net, update='async', generator=torch.Generator().manual_seed(0))
    assert (trace['hub'][:, :, 3] == 0).all()


def test_lesions_are_reproducible_and_stack():
    net = small_net()
    a = damage.remove_units(net, 'hub', number=3, seed=5)
    b = damage.remove_units(net, 'hub', number=3, seed=5)  # chosen from the 5 units still there
    assert not set(a.details) & set(b.details)
    with pytest.raises(ValueError, match='only 2 are left'):
        damage.remove_units(net, 'hub', number=3)
    a.undo()  # undo in any order
    assert run(net)['hub'][:, :, b.details].abs().sum() == 0
    damage.undo_all(net)
    assert net.lesions == []
    c = damage.remove_units(net, 'hub', number=3, seed=5)
    assert c.details == a.details


def test_remove_connections():
    net = small_net()
    p = net.projections['hub->name']
    lesion = damage.remove_connections(net, 'hub->name', proportion=0.25, seed=0)
    removed = lesion.details['hub->name'] == 0
    assert removed.sum() == 8  # a quarter of 4 x 8
    assert (p.effective_weight()[removed] == 0).all()
    assert torch.equal(p.effective_weight()[~removed], p.weight[~removed])
    # removed connections get no gradient, so they stay removed if the damaged network is trained
    losses.mse(net(inputs={'visual': X}, ticks=6)['name'], torch.zeros(3, 6, 4)).backward()
    assert (p.weight.grad[removed] == 0).all() and (p.weight.grad[~removed] != 0).any()
    # a second lesion only picks among the connections still there
    second = damage.remove_connections(net, 'hub->name', number=24, seed=1)
    assert ((second.details['hub->name'] == 0) & removed).sum() == 0
    with pytest.raises(ValueError, match='only 0 are left'):
        damage.remove_connections(net, 'hub->name', number=1)
    damage.undo_all(net)
    assert torch.equal(p.effective_weight(), p.weight)


def test_remove_connections_respects_masks_and_all_projections():
    net = connect.Network()
    net.add_group('a', 2)
    net.add_group('b', 2)
    net.connect('a', 'b', mask=torch.eye(2))
    lesion = damage.remove_connections(net, proportion=1.0)  # all projections
    assert (lesion.details['a->b'] == 0).sum() == 2


def test_weight_noise_and_scale():
    net = small_net()
    p = net.projections['visual->hub']
    w = p.weight.detach().clone()
    noise = damage.weight_noise(net, sd=0.5, projections='visual->hub', seed=0)
    first = p.effective_weight().detach()
    assert torch.allclose(first, w + noise.details['visual->hub'])
    assert torch.equal(p.effective_weight().detach(), first)  # drawn once
    with damage.scale_weights(net, 0.5, projections=['visual->hub']):
        assert torch.allclose(p.effective_weight(), (w + noise.details['visual->hub']) * 0.5)
    noise.undo()
    assert torch.equal(p.effective_weight(), p.weight) and torch.equal(p.weight, w)
    with pytest.raises(ValueError, match='no projection'):
        damage.scale_weights(net, 0.5, projections='nope')


def test_state_dict_is_unchanged_by_damage():
    net = small_net()
    keys = set(net.state_dict())
    with damage.remove_connections(net, proportion=0.5), damage.remove_units(net, 'hub', proportion=0.5):
        assert set(net.state_dict()) == keys
        assert all(torch.equal(v, net.state_dict()[k]) for k, v in small_net().state_dict().items())


def test_sweep():
    pd = pytest.importorskip('pandas')
    net = small_net()
    intact = run(net)['name'].mean().item()
    before = torch.get_rng_state()

    def measure(n):
        return {'mean_name': run(n)['name'].mean().item(), 'n_lesions': len(n.lesions)}

    table = damage.sweep(net, lambda n, level: damage.remove_units(n, 'hub', proportion=level),
                         levels=[0.0, 0.25, 0.5], repeats=3, measure=measure, seed=2)
    assert isinstance(table, pd.DataFrame) and len(table) == 9
    assert list(table.columns) == ['level', 'repeat', 'mean_name', 'n_lesions']
    assert (table['n_lesions'] == 1).all() and net.lesions == []
    assert table[table.level == 0.0]['mean_name'].tolist() == pytest.approx([intact] * 3)
    assert table[table.level == 0.5]['mean_name'].nunique() > 1  # different random damage on each repeat
    again = damage.sweep(net, lambda n, level: damage.remove_units(n, 'hub', proportion=level),
                         levels=[0.0, 0.25, 0.5], repeats=3, measure=measure, seed=2)
    assert again.equals(table)
    assert torch.equal(torch.get_rng_state(), before)


# ------------------------------------------------------------------ ordinary PyTorch models

import copy
import warnings

import torch.nn as nn


class RumelhartNet(nn.Module):
    """As in tutorials/a-feed-forward/rumelhart_network.ipynb."""

    def __init__(self, n_items=8, n_item_rep=8, n_queries=4, n_hidden=15, n_attributes=36):
        super().__init__()
        self.item_rep = nn.Linear(n_items, n_item_rep)
        self.hidden = nn.Linear(n_item_rep + n_queries, n_hidden)
        self.attributes = nn.Linear(n_hidden, n_attributes)

    def forward(self, item, query):
        item_rep = torch.sigmoid(self.item_rep(item))
        hidden = torch.sigmoid(self.hidden(torch.cat([item_rep, query], dim=1)))
        attributes = torch.sigmoid(self.attributes(hidden))
        return {'item_rep': item_rep, 'hidden': hidden, 'attributes': attributes}


ITEM = torch.eye(8).repeat_interleave(4, dim=0)
QUERY = torch.eye(4).repeat(8, 1)


def rumnet(seed=0):
    torch.manual_seed(seed)
    return RumelhartNet()


def test_plain_model_weight_damage_and_exact_undo():
    model = rumnet()
    keys = set(model.state_dict())
    weight = model.hidden.weight
    intact = model(ITEM, QUERY)['attributes'].detach()
    noise = damage.weight_noise(model, sd=1.0, projections='hidden', seed=0)
    removed = damage.remove_connections(model, ['hidden', 'attributes.weight'], proportion=0.5, seed=0)
    assert damage.lesions(model) == [noise, removed]
    keep = removed.details['hidden']
    assert torch.allclose(model.hidden.weight, (weight + noise.details['hidden']) * keep)
    assert not torch.allclose(model(ITEM, QUERY)['attributes'], intact)
    # removed connections stay removed during training, and get no gradient
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model(ITEM, QUERY)['attributes'].sum().backward()
    original = model.parametrizations.hidden.weight.original if hasattr(model, 'parametrizations') else \
        model.hidden.parametrizations.weight.original
    assert (original.grad[keep == 0] == 0).all()
    optimizer.step()
    assert (model.hidden.weight[keep == 0] == 0).all()
    optimizer.zero_grad()
    noise.undo()  # undo in any order
    removed.undo()
    assert set(model.state_dict()) == keys
    assert model.hidden.weight is weight  # the same Parameter, so optimizers still update it
    assert not any(hasattr(m, 'parametrizations') for m in model.modules())


def test_plain_model_undo_restores_exactly():
    model = rumnet()
    intact = model(ITEM, QUERY)['attributes'].detach()
    with damage.scale_weights(model, 0.3), damage.remove_connections(model, proportion=0.3, seed=1):
        assert set(damage.lesions(model)[1].details) == {'item_rep.weight', 'hidden.weight', 'attributes.weight'}
    assert torch.equal(model(ITEM, QUERY)['attributes'].detach(), intact)


def test_plain_model_remove_units():
    model = rumnet()
    with pytest.warns(UserWarning, match='net input'):
        lesion = damage.remove_units(model, 'item_rep', number=3, seed=0)
    out = model(ITEM, QUERY)['item_rep']
    assert torch.allclose(out[:, lesion.details], torch.tensor(0.5))  # sigmoid(0): the documented caveat
    with pytest.raises(ValueError, match='only 5 are left'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            damage.remove_units(model, 'item_rep', number=6)
    damage.undo_all(model)
    assert damage.lesions(model) == []
    # a layer whose output is the activation: removed units are silent
    seq = nn.Sequential(nn.Linear(4, 6), nn.Sigmoid())
    with damage.remove_units(seq, '1', units=[0, 2]):
        assert (seq(torch.rand(3, 4))[:, [0, 2]] == 0).all()


def test_plain_model_sweep():
    model = rumnet()
    table = damage.sweep(model, lambda m, level: damage.weight_noise(m, sd=level), levels=[0.0, 1.0], repeats=2,
                         measure=lambda m: m(ITEM, QUERY)['attributes'].mean().item())
    assert len(table) == 4 and damage.lesions(model) == []


# ------------------------------------------------------------------ the same network in CONNECT

def rumelhart_network():
    net = connect.Network(dt=1.0)
    net.add_group('item', 8, bias=False)
    net.add_group('query', 4, bias=False)
    net.add_group('item_rep', 8, instant=True)
    net.add_group('hidden', 15, instant=True)
    net.add_group('attributes', 36, instant=True)
    net.connect('item', 'item_rep')
    net.connect('item_rep', 'hidden')
    net.connect('query', 'hidden')
    net.connect('hidden', 'attributes')
    return net


def test_connect_version_of_rumelhart_network_matches():
    model = rumnet()
    net = rumelhart_network()
    with torch.no_grad():
        net.projections['item->item_rep'].weight.copy_(model.item_rep.weight)
        net.biases['item_rep'].copy_(model.item_rep.bias)
        net.projections['item_rep->hidden'].weight.copy_(model.hidden.weight[:, :8])
        net.projections['query->hidden'].weight.copy_(model.hidden.weight[:, 8:])
        net.biases['hidden'].copy_(model.hidden.bias)
        net.projections['hidden->attributes'].weight.copy_(model.attributes.weight)
        net.biases['attributes'].copy_(model.attributes.bias)
    expected = model(ITEM, QUERY)
    trace = net(inputs={'item': ITEM, 'query': QUERY}, ticks=1)
    for name in ['item_rep', 'hidden', 'attributes']:
        torch.testing.assert_close(trace.final(name), expected[name])
    with damage.remove_units(net, 'item_rep', units=[1, 2]):
        assert (net(inputs={'item': ITEM, 'query': QUERY}, ticks=1).final('item_rep')[:, [1, 2]] == 0).all()
