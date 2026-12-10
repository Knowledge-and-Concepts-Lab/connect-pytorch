"""Simulated brain damage for CONNECT networks.

Every function here damages a network and returns a `Lesion`, which records what was done and can undo it::

    lesion = connect.damage.remove_units(net, 'hub', proportion=0.3)
    ...
    lesion.undo()

or, for damage that lasts only for a block of code::

    with connect.damage.remove_units(net, 'hub', proportion=0.3):
        trace = net(inputs=..., ticks=20)

Damage never overwrites the network's weights. It is applied each time the weights are used, so:

- `undo` restores the network exactly, and several lesions can be stacked and undone in any order;
- the damage stays in place if the damaged network is trained further (removed units and connections stay removed, and
  get no gradient), which is what simulations of relearning and recovery need;
- saving the network (`state_dict`) saves its undamaged weights.

Which units or connections are removed, and the noise added to weights, are drawn once, when the lesion is made. Pass
`seed` (an integer or a torch.Generator) to make a lesion reproducible.

`sweep` runs the usual experiment: damage at several levels, several times each, measuring performance each time.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional, Union

import torch

from .network import Network

__all__ = ["Lesion", "remove_units", "remove_connections", "weight_noise", "scale_weights", "undo_all", "sweep"]

Seed = Optional[Union[int, torch.Generator]]


class Lesion:
    """A record of damage done to a network. Undo it with `undo()`, or use it in a `with` block.

    Attributes:
        kind: 'remove_units', 'remove_connections', 'weight_noise' or 'scale_weights'.
        target: the group or projection(s) damaged.
        details: what was drawn: for remove_units, the indices of the removed units; for remove_connections, a 0/1
            tensor per projection with 0 for each removed connection; for weight_noise, the noise added to each
            projection.
        active: whether the damage is still in place.
    """

    def __init__(self, net: Network, kind: str, target, details, undo_steps: list[Callable[[], None]], summary: str):
        self.net, self.kind, self.target, self.details = net, kind, target, details
        self._undo_steps = undo_steps
        self.summary = summary
        self.active = True
        net.lesions.append(self)

    def undo(self) -> None:
        """Remove the damage. Undoing a lesion twice does nothing."""
        if not self.active:
            return
        for step in self._undo_steps:
            step()
        self.active = False
        self.net.lesions.remove(self)

    def __enter__(self) -> "Lesion":
        return self

    def __exit__(self, *exc) -> None:
        self.undo()

    def __repr__(self) -> str:
        return f"Lesion({self.summary}{'' if self.active else ', undone'})"


def _generator(seed: Seed) -> Optional[torch.Generator]:
    if seed is None or isinstance(seed, torch.Generator):
        return seed
    return torch.Generator().manual_seed(int(seed))


def _count(proportion: Optional[float], number: Optional[int], available: int, what: str) -> int:
    if (proportion is None) == (number is None):
        raise ValueError("give exactly one of proportion= and number=")
    if proportion is not None:
        if not 0 <= proportion <= 1:
            raise ValueError(f"proportion must be between 0 and 1, got {proportion}")
        number = round(proportion * available)
    if not 0 <= number <= available:
        raise ValueError(f"cannot remove {number} {what}: only {available} are left")
    return number


def _projections(net: Network, projections) -> list[str]:
    if projections is None:
        return list(net.projections)
    if isinstance(projections, str):
        projections = [projections]
    for name in projections:
        if name not in net.projections:
            raise ValueError(f"no projection called {name!r}; the network has {list(net.projections)}")
    return list(projections)


class _Remove:
    """Weight lesion that removes connections: multiplies the weights by a 0/1 tensor."""

    def __init__(self, keep: torch.Tensor):
        self.keep = keep

    def __call__(self, weight: torch.Tensor) -> torch.Tensor:
        return weight * self.keep.to(weight)


def _present(projection) -> torch.Tensor:
    """1 for each connection that exists: not masked out, and not removed by a current lesion."""
    present = torch.ones(projection.weight.shape)
    if projection.mask is not None:
        present = present * projection.mask.cpu()
    for lesion in projection.lesions:
        if isinstance(lesion, _Remove):
            present = present * lesion.keep
    return present


def _add_weight_lesion(net: Network, names: list[str], make_function) -> list[Callable[[], None]]:
    steps = []
    for name in names:
        projection = net.projections[name]
        function = make_function(name, projection)
        projection.lesions.append(function)
        steps.append(lambda p=projection, f=function: p.lesions.remove(f))
    return steps


# ------------------------------------------------------------------------------------------------- kinds of damage

def remove_units(net: Network, group: str, proportion: Optional[float] = None, number: Optional[int] = None,
                 units: Optional[Iterable[int]] = None, seed: Seed = None) -> Lesion:
    """Remove units from a group: they are held at activation 0, so they send nothing to other units.

    Give one of: `proportion` of the group's units, a `number` of units, or the indices of the `units` to remove.
    Units are chosen at random from those not already removed by another lesion.
    """
    if group not in net.groups:
        raise ValueError(f"no group called {group!r}")
    size = net.groups[group].size
    already = torch.ones(size)
    for mask in net.unit_masks.get(group, []):
        already = already * mask
    if units is not None:
        if proportion is not None or number is not None:
            raise ValueError("give units= on its own, without proportion= or number=")
        chosen = torch.as_tensor(list(units), dtype=torch.long)
        if len(chosen) and not (0 <= chosen.min() and chosen.max() < size):
            raise ValueError(f"unit indices must be between 0 and {size - 1}")
    else:
        candidates = torch.nonzero(already).flatten()
        n = _count(proportion, number, len(candidates), f"units from {group!r}")
        chosen = candidates[torch.randperm(len(candidates), generator=_generator(seed))[:n]].sort().values
    mask = torch.ones(size)
    mask[chosen] = 0
    net.unit_masks.setdefault(group, []).append(mask)
    return Lesion(net, "remove_units", group, chosen.tolist(), [lambda: net.unit_masks[group].remove(mask)],
                  f"remove_units {group!r}: {len(chosen)} of {size} units")


def remove_connections(net: Network, projections=None, proportion: Optional[float] = None,
                       number: Optional[int] = None, seed: Seed = None) -> Lesion:
    """Remove connections at random: they are set to 0 and get no gradient.

    Args:
        projections: the name of a projection ('hidden->phonology'), a list of names, or None for all projections.
        proportion: the proportion of each projection's connections to remove (or give `number` instead).
    Connections are chosen from those that exist and have not already been removed, separately for each projection.
    """
    names = _projections(net, projections)
    generator = _generator(seed)
    kept = {}
    for name in names:
        projection = net.projections[name]
        candidates = torch.nonzero(_present(projection).flatten()).flatten()
        n = _count(proportion, number, len(candidates), f"connections from {name!r}")
        removed = candidates[torch.randperm(len(candidates), generator=generator)[:n]]
        keep = torch.ones(projection.weight.numel())
        keep[removed] = 0
        kept[name] = keep.reshape(projection.weight.shape)
    steps = _add_weight_lesion(net, names, lambda name, p: _Remove(kept[name]))
    total = sum(int((k == 0).sum()) for k in kept.values())
    return Lesion(net, "remove_connections", names, kept, steps,
                  f"remove_connections {names}: {total} connections")


def weight_noise(net: Network, sd: float, projections=None, seed: Seed = None) -> Lesion:
    """Add Gaussian noise with standard deviation `sd` to the weights of some projections (None: all of them).

    The noise is drawn once, when the lesion is made, so the damaged network is the same every time it runs.
    Connections that do not exist (masked out or removed by an earlier lesion) stay at 0.
    """
    names = _projections(net, projections)
    generator = _generator(seed)
    noise = {}
    for name in names:
        projection = net.projections[name]
        noise[name] = sd * torch.randn(projection.weight.shape, generator=generator) * _present(projection)
    steps = _add_weight_lesion(net, names, lambda name, p: (lambda w, n=noise[name]: w + n.to(w)))
    return Lesion(net, "weight_noise", names, noise, steps, f"weight_noise sd={sd} on {names}")


def scale_weights(net: Network, factor: float, projections=None) -> Lesion:
    """Multiply the weights of some projections (None: all of them) by `factor`, e.g. 0.5 to halve them."""
    names = _projections(net, projections)
    steps = _add_weight_lesion(net, names, lambda name, p: (lambda w: w * factor))
    return Lesion(net, "scale_weights", names, factor, steps, f"scale_weights x{factor} on {names}")


def undo_all(net: Network) -> None:
    """Undo every lesion currently applied to the network."""
    for lesion in reversed(list(net.lesions)):
        lesion.undo()


# ------------------------------------------------------------------------------------------------- experiments

def sweep(net: Network, damage: Callable[[Network, float], Lesion], levels: Iterable[float], measure: Callable,
          repeats: int = 1, seed: int = 0):
    """Damage the network at each level, `repeats` times, measure it each time, and undo the damage.

    Args:
        damage: a function (net, level) -> Lesion, e.g.
            `lambda net, level: connect.damage.remove_units(net, 'hub', proportion=level)`.
        levels: the damage levels to try.
        measure: a function (net) -> a number, or a dict of numbers (one column each).
        repeats: how many times to repeat each level, with different random damage each time.
        seed: makes the whole sweep reproducible. Each repeat runs with its own seed for PyTorch's random number
            generator, so the lesions drawn do not depend on the order of the sweep, and the random state outside the
            sweep is left as it was.
    Returns a pandas DataFrame with columns level, repeat and the measure(s): one row per level and repeat.
    """
    try:
        import pandas as pd
    except ImportError as error:  # pragma: no cover
        raise ImportError("sweep needs pandas: pip install pandas") from error
    rows = []
    for li, level in enumerate(levels):
        for repeat in range(repeats):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed * 1_000_003 + li * 1009 + repeat)
                lesion = damage(net, level)
                try:
                    with torch.no_grad():
                        result = measure(net)
                finally:
                    lesion.undo()
            row = {"level": level, "repeat": repeat}
            row.update(result if isinstance(result, dict) else {"measure": result})
            rows.append(row)
    return pd.DataFrame(rows)
