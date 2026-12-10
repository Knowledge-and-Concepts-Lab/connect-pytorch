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
