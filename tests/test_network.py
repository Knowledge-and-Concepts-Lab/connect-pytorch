import numpy as np
import pytest
import torch
import torch.nn as nn

import connect
from connect import losses


# ------------------------------------------------------------------ tutorial (d) is the reference behaviour

class ContinuousSpeller(nn.Module):
    """Copied from tutorials/d-continuous-time/continuous_speller.ipynb."""

    def __init__(self, n_inputs, n_hidden, n_outputs, dt=0.1):
        super().__init__()
        self.n_hidden = n_hidden
        self.dt = dt
        self.input_to_hidden = nn.Linear(n_inputs, n_hidden)
        self.hidden_to_hidden = nn.Linear(n_hidden, n_hidden, bias=False)
        self.hidden_to_output = nn.Linear(n_hidden, n_outputs)

    def forward(self, x, dt=None):
        if dt is None:
            dt = self.dt
        n_sequences, n_ticks, _ = x.shape
        net_input = self.input_to_hidden(x)
        hidden = torch.full((n_sequences, self.n_hidden), 0.5)
        hidden_acts = []
        for t in range(n_ticks):
            hidden = dt * torch.sigmoid(net_input[:, t] + self.hidden_to_hidden(hidden)) + (1 - dt) * hidden
            hidden_acts.append(hidden)
        hidden_acts = torch.stack(hidden_acts, dim=1)
        output = self.hidden_to_output(hidden_acts)
        return {'hidden': hidden_acts, 'output': output}


def speller_network(dt=0.1):
    net = connect.Network(dt=dt)
    net.add_group('word', 20, bias=False)
    net.add_group('hidden', 5)
    net.add_group('letters', 9, activation='linear', instant=True)
    net.connect('word', 'hidden')
    net.connect('hidden', 'hidden')
    net.connect('hidden', 'letters')
    return net


def copy_speller_weights(reference, net):
    with torch.no_grad():
        net.projections['word->hidden'].weight.copy_(reference.input_to_hidden.weight)
        net.biases['hidden'].copy_(reference.input_to_hidden.bias)
        net.projections['hidden->hidden'].weight.copy_(reference.hidden_to_hidden.weight)
        net.projections['hidden->letters'].weight.copy_(reference.hidden_to_output.weight)
        net.biases['letters'].copy_(reference.hidden_to_output.bias)


@pytest.mark.parametrize('dt', [0.1, 0.3, 1.0])
def test_matches_tutorial_d(dt):
    torch.manual_seed(0)
    reference = ContinuousSpeller(20, 5, 9, dt=dt)
    net = speller_network(dt)
    copy_speller_weights(reference, net)
    x = torch.tensor(np.repeat(np.eye(20)[:, None, :], 30, axis=1), dtype=torch.float32)
    y = torch.randint(0, 9, (20, 30))

    expected = reference(x)
    trace = net(inputs={'word': x}, ticks=30)
    torch.testing.assert_close(trace['hidden'], expected['hidden'])
    torch.testing.assert_close(trace['letters'], expected['output'])
    assert torch.equal(trace['word'], x)

    nn.CrossEntropyLoss()(expected['output'].reshape(-1, 9), y.reshape(-1)).backward()
    losses.cross_entropy(trace['letters'], y).backward()
    pairs = [(reference.input_to_hidden.weight, net.projections['word->hidden'].weight),
             (reference.input_to_hidden.bias, net.biases['hidden']),
             (reference.hidden_to_hidden.weight, net.projections['hidden->hidden'].weight),
             (reference.hidden_to_output.weight, net.projections['hidden->letters'].weight),
             (reference.hidden_to_output.bias, net.biases['letters'])]
    for a, b in pairs:
        torch.testing.assert_close(b.grad, a.grad)


def test_speller_learns():
    torch.manual_seed(5)
    net = speller_network()
    x = torch.tensor(np.repeat(np.eye(20)[:, None, :], 30, axis=1), dtype=torch.float32)
    y = torch.randint(0, 9, (20, 3)).repeat_interleave(10, dim=1)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    first = None
    for _ in range(100):
        optimizer.zero_grad()
        loss = losses.cross_entropy(net(inputs={'word': x}, ticks=30)['letters'], y)
        loss.backward()
        optimizer.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.85 * first


# ------------------------------------------------------------------ integration

def one_unit(integrate, dt, activation='sigmoid', initial=None):
    net = connect.Network(dt=dt)
    net.add_group('a', 1, activation=activation, integrate=integrate, bias=False, initial=initial)
    return net


def test_activation_averaging_single_unit():
    net = one_unit('activation', 0.1)
    net.add_group('drive', 1, bias=False)
    net.connect('drive', 'a', init=('constant', 2.0))
    trace = net(inputs={'drive': torch.ones(1, 1)}, ticks=50)
    target = torch.sigmoid(torch.tensor(2.0))
    a, expected = 0.5, []
    for _ in range(50):
        a = 0.1 * target + 0.9 * a
        expected.append(a)
    torch.testing.assert_close(trace['a'][0, :, 0], torch.stack(expected))


def test_net_averaging_single_unit():
    net = one_unit('net', 0.2)
    net.add_group('drive', 1, bias=False)
    net.connect('drive', 'a', init=('constant', 3.0))
    trace = net(inputs={'drive': torch.ones(1, 1)}, ticks=20, record_net=True)
    n, expected = 0.0, []
    for _ in range(20):
        n = 0.2 * 3.0 + 0.8 * n
        expected.append(n)
    expected = torch.tensor(expected)
    torch.testing.assert_close(trace.net['a'][0, :, 0], torch.full((20,), 3.0))
    torch.testing.assert_close(trace['a'][0, :, 0], torch.sigmoid(expected))


def test_units_start_at_rest():
    for activation, rest in [('sigmoid', 0.5), ('tanh', 0.0), ('linear', 0.0)]:
        net = one_unit('activation', 0.1, activation)
        assert net(ticks=5)['a'].allclose(torch.tensor(rest))  # no input: stays at rest
    net = one_unit('activation', 0.5, initial=1.0)
    assert net(ticks=1)['a'].item() == pytest.approx(0.5 * 0.5 + 0.5 * 1.0)
    net = connect.Network()
    net.add_group('s', 4, activation='softmax', bias=False)
    assert net(ticks=3)['s'].allclose(torch.tensor(0.25))


def test_group_dt_overrides_network_dt():
    net = connect.Network(dt=0.1)
    net.add_group('drive', 1, bias=False)
    net.add_group('slow', 1, bias=False)
    net.add_group('fast', 1, bias=False, dt=1.0)
    net.connect('drive', 'slow', init=('constant', 10.0))
    net.connect('drive', 'fast', init=('constant', 10.0))
    trace = net(inputs={'drive': torch.ones(1, 1)}, ticks=1)
    assert trace['fast'].item() == pytest.approx(torch.sigmoid(torch.tensor(10.0)).item())
    assert trace['slow'].item() == pytest.approx(0.1 * torch.sigmoid(torch.tensor(10.0)).item() + 0.45)


def test_dt_one_is_a_simple_recurrent_network():
    torch.manual_seed(0)
    net = connect.Network(dt=1.0)
    net.add_group('inp', 3, bias=False)
    net.add_group('hid', 4)
    net.connect('inp', 'hid')
    net.connect('hid', 'hid')
    x = torch.rand(2, 6, 3)
    trace = net(inputs={'inp': x}, ticks=6)
    w_in, w_rec, b = (net.projections['inp->hid'].weight, net.projections['hid->hid'].weight, net.biases['hid'])
    h = torch.full((2, 4), 0.5)
    for t in range(6):
        h = torch.sigmoid(x[:, t] @ w_in.T + h @ w_rec.T + b)
        torch.testing.assert_close(trace['hid'][:, t], h)


def test_sync_update_uses_previous_tick():
    # a chain a -> b -> c of dynamic groups with dt=1: a clamp on a reaches c only on the second tick
    net = connect.Network(dt=1.0)
    for g in 'abc':
        net.add_group(g, 1, activation='linear', bias=False)
    net.connect('a', 'b', init=('constant', 1.0))
    net.connect('b', 'c', init=('constant', 1.0))
    trace = net(inputs={'a': torch.ones(1, 1)}, ticks=3)
    assert trace['b'][0, :, 0].tolist() == [1.0, 1.0, 1.0]
    assert trace['c'][0, :, 0].tolist() == [0.0, 1.0, 1.0]


# ------------------------------------------------------------------ inputs and clamping

def test_nan_means_not_clamped():
    net = connect.Network(dt=1.0)
    net.add_group('a', 2, activation='linear', bias=False)
    net.add_group('drive', 1, bias=False)
    net.connect('drive', 'a', init=('constant', 1.0))
    clamp = torch.tensor([[[5.0, float('nan')], [float('nan'), float('nan')]]])  # (1 example, 2 ticks, 2 units)
    trace = net(inputs={'a': clamp, 'drive': torch.full((1, 1), 3.0)}, ticks=2)
    assert trace['a'][0].tolist() == [[5.0, 3.0], [3.0, 3.0]]


def test_clamp_values_vary_per_tick_and_per_example():
    net = connect.Network()
    net.add_group('a', 1, bias=False)
    x = torch.arange(6.0).reshape(2, 3, 1)
    assert torch.equal(net(inputs={'a': x}, ticks=3)['a'], x)


def test_soft_inputs_add_to_net_input():
    net = connect.Network(dt=1.0)
    net.add_group('a', 2, activation='linear', bias=False)
    trace = net(soft_inputs={'a': torch.tensor([[1.0, float('nan')]])}, ticks=2, record_net=True)
    assert trace['a'][0].tolist() == [[1.0, 0.0], [1.0, 0.0]]


def test_input_errors():
    net = speller_network()
    with pytest.raises(ValueError, match='does not exist'):
        net(inputs={'nope': torch.zeros(1, 3)})
    with pytest.raises(ValueError, match='shape'):
        net(inputs={'word': torch.zeros(1, 3)})
    with pytest.raises(ValueError, match='ticks'):
        net(inputs={'word': torch.zeros(1, 5, 20)}, ticks=4)
    with pytest.raises(ValueError, match='batch size'):
        net(inputs={'word': torch.zeros(2, 20)}, soft_inputs={'hidden': torch.zeros(3, 5)})


# ------------------------------------------------------------------ instant groups

def test_instant_groups_follow_their_senders():
    net = connect.Network(dt=1.0)
    net.add_group('a', 1, activation='linear', bias=False)
    net.add_group('c', 1, activation='linear', bias=False, instant=True)  # added before its sender b
    net.add_group('b', 1, activation='linear', bias=False, instant=True)
    net.connect('a', 'b', init=('constant', 2.0))
    net.connect('b', 'c', init=('constant', 3.0))
    trace = net(inputs={'a': torch.ones(1, 1)}, ticks=2)
    assert trace['b'][0, :, 0].tolist() == [2.0, 2.0]
    assert trace['c'][0, :, 0].tolist() == [6.0, 6.0]


def test_loop_of_instant_groups_is_an_error():
    net = connect.Network()
    net.add_group('a', 1, instant=True)
    net.add_group('b', 1, instant=True)
    net.connect('a', 'b', bidirectional=True)
    with pytest.raises(ValueError, match='loop'):
        net(ticks=1)


# ------------------------------------------------------------------ asynchronous updating

def test_async_uses_latest_activations():
    # with dt=1 and a chain a -> b -> c, async updating can pass a clamp along the whole chain in one tick,
    # but only when b happens to update before c
    net = connect.Network(dt=1.0)
    for g in 'bc':
        net.add_group(g, 1, activation='linear', bias=False)
    net.add_group('a', 1, bias=False)
    net.connect('a', 'b', init=('constant', 1.0))
    net.connect('b', 'c', init=('constant', 1.0))
    seen = set()
    for seed in range(20):
        g = torch.Generator().manual_seed(seed)
        trace = net(inputs={'a': torch.ones(1, 1)}, ticks=1, update='async', generator=g)
        seen.add(trace['c'].item())
    assert seen == {0.0, 1.0}


def test_async_differs_slightly_from_sync():
    torch.manual_seed(0)
    net = speller_network()
    x = torch.tensor(np.repeat(np.eye(20)[:, None, :], 10, axis=1), dtype=torch.float32)
    sync = net(inputs={'word': x}, ticks=10)['hidden']
    asyn = net(inputs={'word': x}, ticks=10, update='async', generator=torch.Generator().manual_seed(1))['hidden']
    assert asyn.shape == sync.shape
    assert not torch.allclose(asyn, sync)  # the hidden units see each other's new values
    assert (asyn - sync).abs().max() < 0.05  # but with dt=0.1 the difference is small


def test_async_gradients_flow():
    net = speller_network()
    x = torch.eye(20)[:4]
    trace = net(inputs={'word': x}, ticks=5, update='async')
    losses.cross_entropy(trace['letters'], torch.zeros(4, 5, dtype=torch.long)).backward()
    assert net.projections['hidden->hidden'].weight.grad.abs().sum() > 0


def test_async_rejects_softmax():
    net = connect.Network()
    net.add_group('s', 3, activation='softmax')
    with pytest.raises(ValueError, match='softmax'):
        net(ticks=1, update='async')


# ------------------------------------------------------------------ projections

def test_mask_removes_connections_and_their_gradient():
    net = connect.Network(dt=1.0)
    net.add_group('a', 2, bias=False)
    net.add_group('b', 2, activation='linear', bias=False)
    mask = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    net.connect('a', 'b', mask=mask, init=('constant', 1.0))
    trace = net(inputs={'a': torch.tensor([[1.0, 2.0]])}, ticks=2)
    assert trace['b'][0, -1].tolist() == [1.0, 2.0]
    trace['b'].sum().backward()
    assert (net.projections['a->b'].weight.grad * (1 - mask)).abs().sum() == 0


def test_bidirectional_and_names():
    net = speller_network()
    net.add_group('extra', 3)
    net.connect('extra', 'hidden', bidirectional=True)
    assert set(net.projections) == {'word->hidden', 'hidden->hidden', 'hidden->letters', 'extra->hidden',
                                    'hidden->extra'}
    assert net.projections['hidden->extra'].weight.shape == (3, 5)
    assert net.projections['hidden->extra'].weight is not net.projections['extra->hidden'].weight
    with pytest.raises(ValueError, match='already exists'):
        net.connect('word', 'hidden')
    with pytest.raises(ValueError, match='no group'):
        net.connect('word', 'nowhere')
    with pytest.raises(ValueError, match='already a group'):
        net.add_group('word', 2)


def test_untrainable_projection():
    net = speller_network()
    net.add_group('fixed', 2)
    p = net.connect('hidden', 'fixed', trainable=False)
    assert not p.weight.requires_grad
    assert p.weight.data_ptr() not in {q.data_ptr() for q in net.parameters() if q.requires_grad}


def test_noise_is_reproducible_with_a_generator():
    net = connect.Network()
    net.add_group('a', 3, noise=1.0)
    first = net(ticks=4, generator=torch.Generator().manual_seed(3))['a']
    second = net(ticks=4, generator=torch.Generator().manual_seed(3))['a']
    assert torch.equal(first, second)
    assert not torch.allclose(first, torch.tensor(0.5))


def test_state_dict_round_trip():
    torch.manual_seed(0)
    a = speller_network()
    b = speller_network()
    b.load_state_dict(a.state_dict())
    x = torch.eye(20)[:3]
    torch.testing.assert_close(a(inputs={'word': x}, ticks=5)['letters'], b(inputs={'word': x}, ticks=5)['letters'])


def test_trace():
    trace = speller_network()(inputs={'word': torch.eye(20)[:2]}, ticks=4)
    assert set(trace.keys()) == {'word', 'hidden', 'letters'}
    assert trace['hidden'].shape == (2, 4, 5)
    assert torch.equal(trace.final('hidden'), trace['hidden'][:, -1])
    assert 'hidden' in trace and 'nope' not in trace
    assert 'hidden: (2, 4, 5)' in repr(trace)


# ------------------------------------------------------------------ losses

def test_losses_ignore_missing_targets():
    output = torch.tensor([[0.2, 0.8], [0.5, 0.5]], requires_grad=True)
    target = torch.tensor([[0.0, float('nan')], [1.0, float('nan')]])
    assert losses.mse(output, target).item() == pytest.approx((0.04 + 0.25) / 2)
    losses.bce(output, target).backward()
    assert output.grad[:, 1].abs().sum() == 0
    logits = torch.randn(2, 3, 4)
    target = torch.tensor([[0, -1, 2], [-1, -1, 3]])
    keep = target != -1
    expected = nn.functional.cross_entropy(logits[keep], target[keep])
    torch.testing.assert_close(losses.cross_entropy(logits, target), expected)
    with pytest.raises(ValueError, match='nothing to learn'):
        losses.mse(output, torch.full((2, 2), float('nan')))
