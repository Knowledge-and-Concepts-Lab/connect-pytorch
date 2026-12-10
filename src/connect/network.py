"""The CONNECT `Network`: named groups of units, projections between them, and continuous-time updating.

See docs/design/network-api.md for the design and the decisions behind it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Optional, Union

import torch
import torch.nn as nn

__all__ = ["Network", "Trace", "Group", "Projection"]

_ACTIVATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "relu": torch.relu,
    "linear": lambda x: x,
    "softmax": lambda x: torch.softmax(x, dim=-1),
}
_INTEGRATE = ("activation", "net")
_UPDATE = ("sync", "async")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass
class Group:
    """A named group of units. Created by `Network.add_group`; see there for the meaning of each field."""

    name: str
    size: int
    activation: str = "sigmoid"
    dt: Optional[float] = None
    integrate: str = "activation"
    bias: bool = True
    noise: float = 0.0
    initial: Optional[float] = None
    instant: bool = False

    def f(self, net: torch.Tensor) -> torch.Tensor:
        return _ACTIVATIONS[self.activation](net)


class Projection(nn.Module):
    """Weighted connections from one group (the sender) to another (the receiver).

    `weight` has shape (receiver size, sender size), as in `nn.Linear`. An optional 0/1 `mask` of the same shape says
    which connections exist; masked-out connections have no effect and receive no gradient.

    `lesions` holds the damage currently applied to the projection (see `connect.damage`): functions that change the
    weights each time they are used, leaving `weight` itself untouched.
    """

    def __init__(self, sender: str, receiver: str, n_in: int, n_out: int, mask=None, init=None, trainable=True):
        super().__init__()
        self.sender, self.receiver = sender, receiver
        self.weight = nn.Parameter(torch.empty(n_out, n_in), requires_grad=trainable)
        _initialise(self.weight, init)
        if mask is not None:
            mask = torch.as_tensor(mask, dtype=self.weight.dtype)
            if mask.shape != (n_out, n_in):
                raise ValueError(f"mask for {sender}->{receiver} must have shape {(n_out, n_in)}, got {tuple(mask.shape)}")
            self.register_buffer("mask", mask)
        else:
            self.mask = None
        self.lesions: list = []

    def effective_weight(self) -> torch.Tensor:
        """The weights as used: after any damage, and with masked-out connections set to 0."""
        weight = self.weight
        for lesion in self.lesions:
            weight = lesion(weight)
        return weight if self.mask is None else weight * self.mask

    def forward(self, sender_activation: torch.Tensor) -> torch.Tensor:
        return sender_activation @ self.effective_weight().T

    def extra_repr(self) -> str:
        n_out, n_in = self.weight.shape
        masked = "" if self.mask is None else f", {int(self.mask.sum())} of {n_out * n_in} connections"
        damaged = f", {len(self.lesions)} lesion(s)" if self.lesions else ""
        return f"{self.sender} ({n_in}) -> {self.receiver} ({n_out}){masked}{damaged}"


def _initialise(weight: torch.Tensor, init) -> None:
    with torch.no_grad():
        if init is None:  # PyTorch's nn.Linear default: uniform within +/- 1/sqrt(number of senders)
            bound = 1 / math.sqrt(weight.shape[1])
            weight.uniform_(-bound, bound)
        elif callable(init):
            init(weight)
        elif init[0] == "uniform":
            weight.uniform_(init[1], init[2])
        elif init[0] == "normal":
            weight.normal_(init[1], init[2])
        elif init[0] == "constant":
            weight.fill_(init[1])
        else:
            raise ValueError(f"unknown init {init!r}: use None, a function, ('uniform', low, high), "
                             "('normal', mean, sd) or ('constant', value)")


class Trace:
    """What happened when a network ran: the activations of every group at every tick.

    `trace[name]` is a tensor of shape (batch, ticks, units). `trace.net[name]` holds net inputs, if the network was
    run with `record_net=True`. Everything is part of the computation graph, so losses computed from a trace can be
    backpropagated through all ticks.
    """

    def __init__(self, activations: dict[str, torch.Tensor], net: Optional[dict[str, torch.Tensor]] = None):
        self.activations = activations
        self.net = net or {}

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.activations[name]

    def __contains__(self, name: str) -> bool:
        return name in self.activations

    def keys(self):
        return self.activations.keys()

    def final(self, name: str) -> torch.Tensor:
        """The activations of a group on the last tick: shape (batch, units)."""
        return self.activations[name][:, -1]

    def __repr__(self) -> str:
        shapes = ", ".join(f"{k}: {tuple(v.shape)}" for k, v in self.activations.items())
        return f"Trace({shapes})"


class Network(nn.Module):
    """A network of named groups of units connected by projections, updated over time.

    Example (the speller from tutorial (d))::

        net = connect.Network(dt=0.1)
        net.add_group('word', 20, bias=False)
        net.add_group('hidden', 5)
        net.add_group('letters', 9, activation='linear', instant=True)
        net.connect('word', 'hidden')
        net.connect('hidden', 'hidden')
        net.connect('hidden', 'letters')
        trace = net(inputs={'word': x}, ticks=30)
    """

    def __init__(self, dt: float = 0.1):
        super().__init__()
        _check_dt(dt, "the network")
        self.dt = dt
        self.groups: dict[str, Group] = {}
        self.biases = nn.ParameterDict()
        self.projections = nn.ModuleDict()
        self.unit_masks: dict[str, list[torch.Tensor]] = {}  # removed units, per group (see connect.damage)
        self.lesions: list = []                              # the damage currently applied, oldest first

    # ---------------------------------------------------------------------------------------------------- building

    def add_group(self, name: str, size: int, activation: str = "sigmoid", dt: Optional[float] = None,
                  integrate: str = "activation", bias: bool = True, noise: float = 0.0,
                  initial: Optional[float] = None, instant: bool = False) -> Group:
        """Add a group of units.

        Args:
            name: the group's name, used to refer to it everywhere else (letters, digits and underscores).
            size: the number of units.
            activation: 'sigmoid', 'tanh', 'relu', 'linear' or 'softmax' (softmax is taken across the group's units).
            dt: the group's own time step; None uses the network's `dt`.
            integrate: what is averaged over time. 'activation' (the default, as in LENS):
                a(t) = dt * f(net(t)) + (1 - dt) * a(t-1). 'net' (as in PMSP): n(t) = dt * net(t) + (1 - dt) * n(t-1),
                a(t) = f(n(t)).
            bias: whether each unit has a learnable bias (starting at 0).
            noise: standard deviation of Gaussian noise added to the net input on every tick.
            initial: the starting value of the averaged quantity: the activation for integrate='activation', the
                net input for integrate='net'. None starts the group at rest: activation f(0), or net input 0.
            instant: if True the group has no dynamics: on every tick it is computed from its senders' current
                activations, like a layer of a feed-forward network.
        """
        if not _NAME.match(name):
            raise ValueError(f"group name {name!r} must start with a letter or underscore and contain only letters, "
                             "digits and underscores")
        if name in self.groups:
            raise ValueError(f"there is already a group called {name!r}")
        if size < 1:
            raise ValueError(f"group {name!r} must have at least one unit")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; choose from {sorted(_ACTIVATIONS)}")
        if integrate not in _INTEGRATE:
            raise ValueError(f"integrate must be one of {_INTEGRATE}, got {integrate!r}")
        if dt is not None:
            _check_dt(dt, f"group {name!r}")
        group = Group(name, size, activation, dt, integrate, bias, noise, initial, instant)
        self.groups[name] = group
        if bias:
            self.biases[name] = nn.Parameter(torch.zeros(size))
        return group

    def connect(self, sender: str, receiver: str, bidirectional: bool = False, mask=None, init=None,
                trainable: bool = True) -> Projection:
        """Connect every unit in `sender` to every unit in `receiver` (or only those allowed by `mask`).

        Args:
            bidirectional: also create a projection from `receiver` back to `sender`, with its own weights.
            mask: optional 0/1 tensor of shape (receiver size, sender size) saying which connections exist.
            init: None (PyTorch's default), a function that fills the weight tensor, ('uniform', low, high),
                ('normal', mean, sd) or ('constant', value).
            trainable: whether the weights are learned.
        Returns the projection; its weights are `projection.weight`, shape (receiver size, sender size).
        """
        for g in (sender, receiver):
            if g not in self.groups:
                raise ValueError(f"no group called {g!r}; add it with add_group first")
        key = f"{sender}->{receiver}"
        if key in self.projections:
            raise ValueError(f"{key} already exists")
        projection = Projection(sender, receiver, self.groups[sender].size, self.groups[receiver].size,
                                mask=mask, init=init, trainable=trainable)
        self.projections[key] = projection
        if bidirectional and sender != receiver:
            reverse_mask = None if mask is None else torch.as_tensor(mask).T
            self.connect(receiver, sender, mask=reverse_mask, init=init, trainable=trainable)
        return projection

    def incoming(self, name: str) -> list[Projection]:
        """The projections that send to a group."""
        return [p for p in self.projections.values() if p.receiver == name]

    # ---------------------------------------------------------------------------------------------------- running

    def forward(self, inputs: Optional[dict] = None, soft_inputs: Optional[dict] = None, ticks: int = 1,
                update: str = "sync", record_net: bool = False,
                generator: Optional[torch.Generator] = None) -> Trace:
        """Run the network for `ticks` ticks and return a `Trace` of every group's activations.

        Args:
            inputs: {group: values} to hard-clamp: the group's activations are set to these values. Values have
                shape (batch, units), the same on every tick, or (batch, ticks, units). NaN means "not clamped here":
                that unit runs freely on that tick.
            soft_inputs: {group: values} added to the group's net input on every tick, as an external input. Same
                shapes as `inputs`; NaN counts as 0.
            ticks: the number of updates.
            update: 'sync' (all units update together from the previous tick's activations) or 'async' (units update
                one at a time, in a new random order on every tick, each using the latest activations).
            record_net: also record each group's net input in `trace.net`.
            generator: a torch.Generator for the random update order (async) and noise, for reproducibility.
        """
        if update not in _UPDATE:
            raise ValueError(f"update must be one of {_UPDATE}, got {update!r}")
        inputs, soft_inputs = inputs or {}, soft_inputs or {}
        batch = self._batch_size(inputs, soft_inputs)
        hard = {g: self._per_tick(g, v, ticks, batch, "inputs") for g, v in inputs.items()}
        soft = {g: self._per_tick(g, v, ticks, batch, "soft_inputs") for g, v in soft_inputs.items()}
        order = self._instant_order()
        dynamic = [g for g in self.groups.values() if not g.instant]
        ref = next(iter(self.parameters()), torch.zeros(()))
        device, dtype = ref.device, ref.dtype

        # starting state: the averaged quantity ('state') and the activation of every group
        state, act = {}, {}
        for g in self.groups.values():
            if g.integrate == "net":
                n0 = 0.0 if g.initial is None else g.initial
                state[g.name] = torch.full((batch, g.size), float(n0), device=device, dtype=dtype)
                act[g.name] = g.f(state[g.name])
            else:
                if g.initial is None:  # at rest: the activation of a unit with no input
                    state[g.name] = g.f(torch.zeros(batch, g.size, device=device, dtype=dtype))
                else:
                    state[g.name] = torch.full((batch, g.size), float(g.initial), device=device, dtype=dtype)
                act[g.name] = state[g.name]
        alive = self._alive(device, dtype)  # {group: 0/1 per unit} for groups with removed units
        self._silence(alive, act, state, self.groups)

        history = {name: [] for name in self.groups}
        net_history = {name: [] for name in self.groups} if record_net else None

        for t in range(ticks):
            clamp_t = {g: v[:, t] for g, v in hard.items()}
            # 1. hard-clamped values for this tick are visible to every receiver
            source = dict(act)
            for g, v in clamp_t.items():
                source[g] = torch.where(torch.isnan(v), act[g], v)
                if g in alive:  # a removed unit stays silent even when clamped
                    source[g] = source[g] * alive[g]
            # 2. the dynamic (non-instant) groups
            if update == "sync":
                nets = {g.name: self._net_input(g, source, soft, t, generator) for g in dynamic}
                for g in dynamic:
                    state[g.name], act[g.name] = self._integrate(g, nets[g.name], state[g.name])
                    if record_net:
                        net_history[g.name].append(nets[g.name])
            else:
                self._async_tick(dynamic, source, state, act, soft, t, clamp_t, generator, net_history, alive)
            for g, v in clamp_t.items():
                if not self.groups[g].instant:
                    act[g] = torch.where(torch.isnan(v), act[g], v)
                    state[g] = act[g] if self.groups[g].integrate == "activation" else state[g]
            self._silence(alive, act, state, [g.name for g in dynamic])
            # 3. instant groups, from this tick's activations
            for g in order:
                net = self._net_input(g, act, soft, t, generator)
                act[g.name] = state[g.name] = g.f(net)
                if g.name in clamp_t:
                    act[g.name] = torch.where(torch.isnan(clamp_t[g.name]), act[g.name], clamp_t[g.name])
                self._silence(alive, act, state, [g.name])
                if record_net:
                    net_history[g.name].append(net)
            for name in self.groups:
                history[name].append(act[name])

        activations = {name: torch.stack(h, dim=1) for name, h in history.items()}
        nets = {name: torch.stack(h, dim=1) for name, h in net_history.items() if h} if record_net else None
        return Trace(activations, nets)

    def _alive(self, device, dtype) -> dict[str, torch.Tensor]:
        alive = {}
        for name, masks in self.unit_masks.items():
            if masks:
                m = torch.ones(self.groups[name].size, device=device, dtype=dtype)
                for mask in masks:
                    m = m * mask.to(device=device, dtype=dtype)
                alive[name] = m
        return alive

    def _silence(self, alive: dict, act: dict, state: dict, names) -> None:
        """Hold removed units at 0."""
        for name in names:
            if name in alive:
                act[name] = act[name] * alive[name]
                if self.groups[name].integrate == "activation" or self.groups[name].instant:
                    state[name] = act[name]

    def _net_input(self, g: Group, source: dict, soft: dict, t: int, generator) -> torch.Tensor:
        batch = next(iter(source.values())).shape[0]
        net = torch.zeros(batch, g.size, device=next(iter(source.values())).device)
        for p in self.incoming(g.name):
            net = net + p(source[p.sender])
        if g.bias:
            net = net + self.biases[g.name]
        if g.name in soft:
            net = net + torch.nan_to_num(soft[g.name][:, t], nan=0.0)
        if g.noise > 0:
            net = net + g.noise * torch.randn(net.shape, generator=generator, device=net.device)
        return net

    def _integrate(self, g: Group, net: torch.Tensor, previous: torch.Tensor):
        dt = self.dt if g.dt is None else g.dt
        if g.integrate == "net":
            new = dt * net + (1 - dt) * previous
            return new, g.f(new)
        new = dt * g.f(net) + (1 - dt) * previous
        return new, new

    def _async_tick(self, dynamic, source, state, act, soft, t, clamp_t, generator, net_history, alive):
        """Update the units of the dynamic groups one at a time, in a random order, each from the latest activations."""
        for g in dynamic:
            if g.activation == "softmax":
                raise ValueError(f"group {g.name!r}: softmax groups cannot be updated asynchronously")
        # work with lists of single-unit columns, so that each unit can be replaced without in-place operations
        cols = {g.name: list(source[g.name].unbind(dim=1)) for g in self.groups.values()}
        st = {g.name: list(state[g.name].unbind(dim=1)) for g in dynamic}
        units = [(g, i) for g in dynamic for i in range(g.size)]
        nets_this_tick = {g.name: [None] * g.size for g in dynamic}
        for k in torch.randperm(len(units), generator=generator).tolist():
            g, i = units[k]
            if g.name in alive and alive[g.name][i] == 0:
                continue  # a removed unit stays at 0
            net = sum((torch.stack(cols[p.sender], dim=1) @ p.effective_weight()[i] for p in self.incoming(g.name)),
                      torch.zeros(()))
            if g.bias:
                net = net + self.biases[g.name][i]
            if g.name in soft:
                net = net + torch.nan_to_num(soft[g.name][:, t, i], nan=0.0)
            if g.noise > 0:
                net = net + g.noise * torch.randn(cols[g.name][i].shape, generator=generator)
            dt = self.dt if g.dt is None else g.dt
            if g.integrate == "net":
                st[g.name][i] = dt * net + (1 - dt) * st[g.name][i]
                cols[g.name][i] = g.f(st[g.name][i])
            else:
                st[g.name][i] = cols[g.name][i] = dt * g.f(net) + (1 - dt) * st[g.name][i]
            if g.name in clamp_t:  # a clamped unit keeps its clamped value (NaN: it runs freely)
                c = clamp_t[g.name][:, i]
                cols[g.name][i] = torch.where(torch.isnan(c), cols[g.name][i], c)
                if g.integrate == "activation":
                    st[g.name][i] = cols[g.name][i]
            nets_this_tick[g.name][i] = net
        for g in dynamic:
            act[g.name] = torch.stack(cols[g.name], dim=1)
            state[g.name] = torch.stack(st[g.name], dim=1)
            if net_history is not None:
                filled = [n if n is not None else torch.full_like(cols[g.name][i], float("nan"))
                          for i, n in enumerate(nets_this_tick[g.name])]
                net_history[g.name].append(torch.stack(filled, dim=1))

    # ---------------------------------------------------------------------------------------------------- helpers

    def _instant_order(self) -> list[Group]:
        """Instant groups in an order where each comes after the instant groups that send to it."""
        instant = {name for name, g in self.groups.items() if g.instant}
        order, done = [], set()
        remaining = set(instant)
        while remaining:
            ready = [n for n in sorted(remaining)
                     if all(p.sender not in instant or p.sender in done for p in self.incoming(n))]
            if not ready:
                raise ValueError(f"instant groups {sorted(remaining)} form a loop; at least one group in a loop must "
                                 "have dynamics (instant=False)")
            for n in ready:
                order.append(self.groups[n])
                done.add(n)
                remaining.discard(n)
        return order

    def _batch_size(self, inputs: dict, soft_inputs: dict) -> int:
        sizes = {torch.as_tensor(v).shape[0] for v in list(inputs.values()) + list(soft_inputs.values())}
        if len(sizes) > 1:
            raise ValueError(f"all inputs must have the same batch size (first dimension); got {sorted(sizes)}")
        return sizes.pop() if sizes else 1

    def _per_tick(self, name: str, values, ticks: int, batch: int, argument: str) -> torch.Tensor:
        if name not in self.groups:
            raise ValueError(f"{argument} names a group {name!r} that does not exist")
        size = self.groups[name].size
        ref = next(iter(self.parameters()), torch.zeros(()))
        v = torch.as_tensor(values, dtype=ref.dtype, device=ref.device)
        if v.dim() == 2 and v.shape[1] == size:
            v = v[:, None, :].expand(v.shape[0], ticks, size)
        if v.dim() != 3 or v.shape[0] != batch or v.shape[2] != size:
            raise ValueError(f"{argument}[{name!r}] must have shape (batch, {size}) or (batch, ticks, {size}); "
                             f"got {tuple(v.shape)}")
        if v.shape[1] != ticks:
            raise ValueError(f"{argument}[{name!r}] has {v.shape[1]} ticks but the network is running for {ticks}")
        return v

    def extra_repr(self) -> str:
        lines = [f"dt={self.dt}"]
        for g in self.groups.values():
            details = [g.activation]
            if g.instant:
                details.append("instant")
            else:
                details.append(f"integrate={g.integrate}")
                if g.dt is not None:
                    details.append(f"dt={g.dt}")
            if g.noise:
                details.append(f"noise={g.noise}")
            lines.append(f"group {g.name}: {g.size} units ({', '.join(details)})")
        return "\n".join(lines)


def _check_dt(dt: float, what: str) -> None:
    if not 0 < dt <= 1:
        raise ValueError(f"dt for {what} must be greater than 0 and at most 1, got {dt}")
