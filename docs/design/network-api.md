# CONNECT `Network` API: a sketch for review

**Status:** reviewed by TR, 2026-12-09; the API is approved, and the decisions are recorded at the end. Not built yet.
The code below shows how the library will be *used*.

## What the library is for

The plain-PyTorch tutorials (a)–(d) write every network as its own class, with the time loop written out by hand. That
is good for learning, but it becomes unwieldy for the models in tutorials (e)–(g), which need:

- several groups of units, connected in both directions, all updating over time (PMSP, hub-and-spokes);
- inputs that are clamped for part of a trial, or only nudge units rather than fixing them;
- targets that apply only on some ticks (for example, only once the network has had time to settle);
- damage: removing units or connections, adding noise, and doing so reversibly and repeatedly.

CONNECT provides one class, `Network`, in which you describe the network the way you would draw it, as named groups of
units and the projections between them, in the spirit of LENS's `addGroup` and `connectGroups`. Running the network
returns the activations of every group at every tick. Training stays an ordinary PyTorch loop: a `Network` is an
`nn.Module`, so optimizers, `state_dict`, saving and loading all work as usual.

## The speller from tutorial (d), written with CONNECT

```python
import connect

net = connect.Network(dt=0.1)
net.add_group('word', 20)                                      # input: clamped when we run the network
net.add_group('hidden', 5, activation='sigmoid')
net.add_group('letters', 9, activation='linear', instant=True)  # read out on the same tick; see below
net.connect('word', 'hidden')
net.connect('hidden', 'hidden')
net.connect('hidden', 'letters')

trace = net(inputs={'word': x}, ticks=30)    # x: (words, units), the same at every tick
trace['letters']                              # (words, 30 ticks, 9 units)
trace['hidden']                               # (words, 30 ticks, 5 units)
```

Training is the same loop as in the notebook:

```python
optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
for epoch in range(3000):
    optimizer.zero_grad()
    trace = net(inputs={'word': x}, ticks=30)
    loss = connect.losses.cross_entropy(trace['letters'], y)
    loss.backward()
    optimizer.step()
```

The same random seed does not give the same starting weights as tutorial (d), because the library creates its
parameters in a different order. So the library's first test (`tests/test_network.py::test_matches_tutorial_d`)
copies (d)'s weights into a `Network` and checks that every tick's activations, and every gradient, match (d)'s.
Biases start at zero; projection weights start like PyTorch's `nn.Linear`, uniform within ±1/√(number of senders).

## Groups

```python
net.add_group(name, size,
              activation='sigmoid',    # 'sigmoid', 'tanh', 'relu', 'linear' or 'softmax'
              dt=None,                 # None: use the network's dt; set per group for faster or slower units
              integrate='activation',  # 'activation' (default, as in LENS) or 'net': what is averaged over time
              bias=True,               # a learnable bias for each unit
              noise=0.0,               # s.d. of Gaussian noise added to the net input on every tick
              initial=None,            # starting activation; None = rest, f(0) (0.5 for sigmoid units)
              instant=False)           # True: no time-averaging; computed from the current tick's activations
```

**Time-averaging.** On every tick, each non-instant group updates as in tutorial (d):

- `integrate='activation'` (the default): a(t) = dt · f(Σ w·a + b + noise + soft input) + (1 − dt) · a(t − 1). This
  is LENS's default, what the old TensorFlow `connectionist` package did, and what tutorial (d) does.
- `integrate='net'`: net(t) = dt · (Σ w·a + b + ...) + (1 − dt) · net(t − 1); a(t) = f(net(t)). This is PMSP (1996)
  equation 15 and LENS's `IN_INTEGR`; `connect.models.pmsp` uses it.

**Instant groups** have no dynamics of their own: on each tick they are computed from their senders' *current*
activations, like a layer of a feed-forward network. The speller's letter units are an example. Instant groups are
computed after the others on each tick, in the order the connections imply; a loop made only of instant groups would
be an error.

## Projections

```python
net.connect(sender, receiver,
            bidirectional=False,   # True also creates receiver -> sender (separate weights), as in LENS
            mask=None,             # optional 0/1 tensor (receiver × sender): which connections exist
            init=None,             # None: PyTorch's default; or e.g. ('uniform', -0.1, 0.1)
            trainable=True)
```

Each projection is a weight matrix, reachable as `net.projections['hidden->letters'].weight`. `mask` gives sparse or
structured connectivity; masked-out weights stay at zero during training. Connecting a group to itself
(`net.connect('hidden', 'hidden')`) gives recurrent connections within the group.

## Running the network

```python
trace = net(inputs=None, soft_inputs=None, ticks=30, update='sync', record_net=False, generator=None)
```

### Inputs: hard and soft clamping

- `inputs={'word': x}` **hard-clamps** a group: its activations are *set* to the values given, and it ignores its own
  incoming connections.
- `soft_inputs={'visual': x}` adds the values to the group's net input on every tick, as an external input. The units
  still integrate over time and still receive input from the rest of the network, so a soft input nudges a group rather
  than fixing it.

Either can be given as (batch, units), meaning the same at every tick, or (batch, ticks, units), changing over time.
**`NaN` means "not clamped here"**: a hard-clamped group with `NaN` for some ticks runs freely on those ticks. This is
how you present an input for the first 10 ticks and then remove it.

### The order of events on each tick (`update='sync'`)

1. Hard-clamped groups take their values for this tick.
2. Every other non-instant group computes its net input from the activations at the end of the *previous* tick (and
   from the clamped values of this tick), then updates, all at the same time.
3. Instant groups are computed from the activations just produced.

This order is what makes the speller above identical to tutorial (d).

### Asynchronous updating (`update='async'`)

On each tick the units of all non-clamped groups are updated one at a time, in a new random order on every tick, each
using the most recent activations of the units that send to it, including any already updated on this tick. This is
the classic updating scheme of Hopfield and interactive-activation networks. It is much slower than synchronous
updating, because units are updated one by one, so it suits small networks.

### The trace

`trace[name]` gives a group's activations as a tensor of shape (batch, ticks, units). `trace.final(name)` gives the
last tick only. With `record_net=True`, `trace.net[name]` gives the net inputs too. Everything in the trace is part of
the computation graph, so a loss computed from it can be backpropagated through every tick.

## Targets and losses

Targets are tensors of the same shape as the group's trace, (batch, ticks, units), or (batch, units) for "the same on
every tick". **`NaN` means "no target here"**, so error is only counted where there is a target. This is how you
train a network only on its settled state, or give it a grace period at the start of each letter:

```python
targets = torch.full((n_words, 30, 61), float('nan'))
targets[:, 20:] = phonology[:, None, :]       # targets only for the last 10 ticks

loss = connect.losses.mse(trace['phonology'], targets)            # NaN entries ignored
loss = connect.losses.bce(trace['phonology'], targets)            # for sigmoid units
loss = connect.losses.cross_entropy(trace['letters'], y)          # y: class numbers, with -1 meaning "no target"
```

## Damage

All damage functions return a `Lesion` record that can be undone, and can be used in a `with` block so that the
damage lasts only for that block:

```python
lesion = connect.damage.remove_units(net, 'hub', proportion=0.3)          # silence 30% of the hub units
lesion = connect.damage.remove_units(net, 'hub', units=[0, 5])            # or particular units (or number=)
lesion = connect.damage.remove_connections(net, 'hidden->phonology', proportion=0.5)
lesion = connect.damage.weight_noise(net, sd=0.2, projections=['hub->visual'], seed=1)
lesion = connect.damage.scale_weights(net, 0.5, projections=['hub->visual'])
lesion.undo()
connect.damage.undo_all(net)                   # net.lesions lists the damage currently applied

with connect.damage.remove_units(net, 'hub', proportion=0.3):
    trace = net(inputs=..., ticks=30)          # damaged here; restored afterwards
```

A removed unit is held at activation 0 on every tick, even in a clamped group, so it sends nothing. Removed connections
are set to 0. `projections=None` means every projection. `lesion.details` records what was drawn: the removed units,
a 0/1 tensor of kept connections per projection, or the noise added to each projection.

Damage never overwrites weights: each projection keeps a list of the lesions applied to it, and applies them each time
its weights are used (the network does the same for removed units). Removed units and connections therefore stay
removed if the damaged network is retrained, and get no gradient, which is what relearning and recovery simulations
need; lesions can be stacked and undone in any order; `undo` restores the original network exactly; and `state_dict`
always holds the undamaged weights. (The first plan used PyTorch's `parametrize`, but that renames the weights in the
`state_dict` while a lesion is on and can only remove all of a weight's parametrizations at once.) Which units or
connections are removed, and the noise, are drawn once, when the lesion is made; `seed=` (an integer or a
`torch.Generator`) makes a lesion reproducible. A second lesion of the same kind chooses only among the units or
connections still present, so damage can be made progressively worse.

For the usual experiment, damaging the network at several severities, several times each, and measuring performance:

```python
results = connect.damage.sweep(net,
                               damage=lambda net, level: connect.damage.remove_units(net, 'hub', proportion=level),
                               levels=[0.0, 0.1, 0.2, 0.4, 0.6],
                               repeats=10,
                               measure=lambda net: accuracy(net, test_items),
                               seed=0)
# results: a table (pandas DataFrame) with columns level, repeat and the measure (or one column per key, if measure
# returns a dict), one row per level and repeat. Each repeat runs with its own seed for PyTorch's random number
# generator, so the sweep is reproducible and the random state outside it is left unchanged.
```

## Ready-made models

The models of tutorials (e)–(g) become functions that build a `Network` from the same pieces, so students can read how
each is put together:

```python
net = connect.models.pmsp(hidden=100, dt=0.2)            # PMSP (1996) simulation 3: orthography -> hidden <-> phonology
net = connect.models.hub_and_spokes(spokes={'visual': 32, 'verbal': 32, 'encyclopedic': 32}, hub=64)
```

## What is not planned for the first version

- **Variable-length events.** LENS can move on to the next event once the outputs reach a criterion, or after a
  minimum and maximum time. Here every example runs for a fixed number of ticks; `NaN` targets can stand in for grace
  periods. This is wanted for a later version (question 5), so the first version should not rule it out: the tick loop
  should live in one place, where an event schedule could later decide when each example moves on.
- **Training helpers.** Training stays an explicit PyTorch loop, as in the tutorials. A small helper could come later.
- **Plotting.** Plots stay in the notebooks for now.

## Questions for you

1. **Default integration.** We agreed on net-input averaging (`integrate='net'`). In the speller, both rules give the
   same time course of hidden-state grouping, but they train differently: SGD with learning rate 10 works with
   activation averaging and fails with net-input averaging. Should `'activation'` stay available as an option
   (proposed), and is `'net'` still the right default?

   TR: activation should definitely stay available as an option. I am wondering if it should also be the default; I think it is in LENS?
2. **Instant groups.** Are they worth having? They are needed to reproduce tutorial (d) exactly, and they make it easy
   to add a feed-forward read-out to a recurrent network. The alternative is to make every group continuous, as in
   LENS, and give up exact equivalence with (d).

   TR: I think they are worth having.

3. **Asynchronous updating with dt below 1.** In the classic schemes, dt is effectively 1. Should `update='async'`
   require `dt=1`, or allow any dt (proposed)?

   TR: It should allow any dt

4. **Hard clamping by default.** `inputs=` hard-clamps and `soft_inputs=` soft-clamps. Is that the right way round for
   your models? Hub-and-spokes typically uses soft input on one spoke.

   TR: Yes, this is the right way round.

5. **Variable-length events.** Is a fixed number of ticks per example enough for your teaching and research models, or
   do you need LENS-style criterion-based timing in the first version?

   TR: It would be *great* to have LENS-style criterion-based timing at some point. But if it seems like that will complicate things in this initial draft, we can hold that off for a future development. 

6. **Names.** `add_group` / `connect` / `trace` / `remove_units`: do these read naturally to you and your students?

Yes these are good names.

## Decisions (2026-12-09)

| Question | Decision |
| --- | --- |
| 1. Integration | `'activation'` is the default, as in LENS and the old package; `'net'` (PMSP equation 15) is available. Tutorial (d) uses activation averaging to match. |
| 2. Instant groups | Keep them. |
| 3. Async with dt below 1 | Allowed: `update='async'` works with any `dt`. |
| 4. Clamping | `inputs=` hard-clamps, `soft_inputs=` soft-clamps. |
| 5. Variable-length events | Not in the first version, but wanted later; the design should leave room for it. |
| 6. Names | `add_group`, `connect`, `trace`, `remove_units` and the rest as proposed. |
