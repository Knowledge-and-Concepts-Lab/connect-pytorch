"""Simulated brain damage, for CONNECT networks and for ordinary PyTorch models.

Every function here damages a model and returns a `Lesion`, which records what was done and can undo it::

    lesion = connect.damage.remove_units(net, 'hub', proportion=0.3)
    ...
    lesion.undo()

or, for damage that lasts only for a block of code::

    with connect.damage.remove_units(net, 'hub', proportion=0.3):
        trace = net(inputs=..., ticks=20)

Damage never overwrites the model's weights: it is applied each time the weights are used. So:

- `undo` restores the model exactly, and several lesions can be stacked and undone in any order;
- the damage stays in place if the damaged model is trained further (removed units and connections stay removed, and
  get no gradient), which is what simulations of relearning and recovery need.

Which units or connections are removed, and the noise added to weights, are drawn once, when the lesion is made. Pass
`seed` (an integer or a torch.Generator) to make a lesion reproducible.

**CONNECT networks.** Units are those of a group (`'hub'`); weights are those of a projection (`'hub->name'`). A removed
unit is held at activation 0. Saving the network (`state_dict`) always saves its undamaged weights.

**Ordinary PyTorch models** (any `nn.Module`). Weights are named by the layer that holds them (`'hidden'` for
`model.hidden.weight`, or `'hidden.weight'`); `projections=None` means every layer with a weight matrix. Units are the
outputs of a layer (`remove_units(model, 'hidden', ...)` sets those outputs to 0). Two things to know:

- If the layer is an `nn.Linear` whose output then goes through an activation function in `forward` (as in
  `torch.sigmoid(self.hidden(x))`), its outputs are net inputs, and a "removed" sigmoid unit sits at 0.5, not 0. To
  silence units completely, remove them from a layer whose output is the activation (e.g. an `nn.Sequential` ending
  in `nn.Sigmoid()`), or build the model as a CONNECT network.
- Weight damage uses PyTorch's `torch.nn.utils.parametrize`, which renames the damaged weights in the `state_dict`
  while the damage is in place (e.g. `hidden.parametrizations.weight.original`). Undo the damage before saving.

`sweep` runs the usual experiment: damage at several levels, several times each, measuring performance each time.
"""

from __future__ import annotations

import warnings
import weakref
from typing import Callable, Iterable, Optional, Union

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

from .network import Network

__all__ = ["Lesion", "remove_units", "remove_connections", "weight_noise", "scale_weights", "lesions", "undo_all",
           "sweep"]

Seed = Optional[Union[int, torch.Generator]]

_PLAIN_LESIONS: "weakref.WeakKeyDictionary[nn.Module, list]" = weakref.WeakKeyDictionary()
_PLAIN_UNIT_MASKS: "weakref.WeakKeyDictionary[nn.Module, list]" = weakref.WeakKeyDictionary()


def lesions(model: nn.Module) -> list:
    """The lesions currently applied to a model, oldest first."""
    if isinstance(model, Network):
        return model.lesions
    return _PLAIN_LESIONS.setdefault(model, [])


class Lesion:
    """A record of damage done to a model. Undo it with `undo()`, or use it in a `with` block.

    Attributes:
        kind: 'remove_units', 'remove_connections', 'weight_noise' or 'scale_weights'.
        target: the group, layer or projection(s) damaged.
        details: what was drawn: for remove_units, the indices of the removed units; for remove_connections, a 0/1
            tensor per projection with 0 for each removed connection; for weight_noise, the noise added to each
            projection; for scale_weights, the factor.
        active: whether the damage is still in place.
    """

    def __init__(self, model: nn.Module, kind: str, target, details, undo_steps: list[Callable[[], None]],
                 summary: str):
        self.model, self.kind, self.target, self.details = model, kind, target, details
        self._undo_steps = undo_steps
        self.summary = summary
        self.active = True
        lesions(model).append(self)

    def undo(self) -> None:
        """Remove the damage. Undoing a lesion twice does nothing."""
        if not self.active:
            return
        for step in self._undo_steps:
            step()
        self.active = False
        lesions(self.model).remove(self)

    def __enter__(self) -> "Lesion":
        return self

    def __exit__(self, *exc) -> None:
        self.undo()

    def __repr__(self) -> str:
        return f"Lesion({self.summary}{'' if self.active else ', undone'})"


# ------------------------------------------------------------------------------------------------- helpers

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


class _Remove:
    """Weight lesion that removes connections: multiplies the weights by a 0/1 tensor."""

    def __init__(self, keep: torch.Tensor):
        self.keep = keep

    def __call__(self, weight: torch.Tensor) -> torch.Tensor:
        return weight * self.keep.to(weight)


class _LesionStack(nn.Module):
    """The parametrization registered on a damaged weight of an ordinary PyTorch model: applies its lesions in turn."""

    def __init__(self):
        super().__init__()
        self.functions: list = []

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        for function in self.functions:
            weight = function(weight)
        return weight


class _WeightTarget:
    """A weight matrix that can be damaged: a CONNECT projection, or the weight of a layer in an ordinary model."""

    def __init__(self, model: nn.Module, name: str):
        self.name = name
        if isinstance(model, Network):
            if name not in model.projections:
                raise ValueError(f"no projection called {name!r}; the network has {list(model.projections)}")
            self.projection = model.projections[name]
            self.module = None
            self.shape = self.projection.weight.shape
            self.mask = self.projection.mask
        else:
            module_name, _, tensor_name = name.rpartition(".") if name.endswith(".weight") else (name, "", "weight")
            try:
                self.module = model.get_submodule(module_name) if module_name else model
            except AttributeError:
                raise ValueError(f"no layer called {module_name!r} in the model") from None
            if not isinstance(getattr(self.module, tensor_name, None), torch.Tensor):
                raise ValueError(f"layer {module_name!r} has no weight")
            self.projection = None
            self.shape = getattr(self.module, tensor_name).shape
            self.mask = None

    def lesion_functions(self) -> list:
        if self.projection is not None:
            return self.projection.lesions
        if parametrize.is_parametrized(self.module, "weight"):
            return [f for p in self.module.parametrizations.weight if isinstance(p, _LesionStack) for f in p.functions]
        return []

    def present(self) -> torch.Tensor:
        """1 for each connection that exists: not masked out, and not removed by a current lesion."""
        present = torch.ones(self.shape)
        if self.mask is not None:
            present = present * self.mask.cpu()
        for function in self.lesion_functions():
            if isinstance(function, _Remove):
                present = present * function.keep
        return present

    def add(self, function) -> Callable[[], None]:
        """Apply a lesion function to the weight; return the step that takes it off again."""
        if self.projection is not None:
            self.projection.lesions.append(function)
            return lambda: self.projection.lesions.remove(function)
        module = self.module
        stack = None
        if parametrize.is_parametrized(module, "weight"):
            stack = next((p for p in module.parametrizations.weight if isinstance(p, _LesionStack)), None)
        if stack is None:
            stack = _LesionStack()
            parametrize.register_parametrization(module, "weight", stack)
        stack.functions.append(function)

        def remove():
            stack.functions.remove(function)
            if not stack.functions:  # the last lesion on this weight: take the parametrization off entirely
                others = [p for p in module.parametrizations.weight if p is not stack]
                if others:
                    raise RuntimeError("cannot undo: the weight has other parametrizations besides CONNECT's lesions")
                parametrize.remove_parametrizations(module, "weight", leave_parametrized=False)
        return remove


def _weight_targets(model: nn.Module, projections) -> list[_WeightTarget]:
    if projections is None:
        if isinstance(model, Network):
            names = list(model.projections)
        else:
            names = [f"{n}.weight" if n else "weight" for n, m in model.named_modules()
                     if isinstance(getattr(m, "weight", None), torch.Tensor) and getattr(m, "weight").dim() >= 2]
            if not names:
                raise ValueError("the model has no layers with weight matrices")
    else:
        names = [projections] if isinstance(projections, str) else list(projections)
    return [_WeightTarget(model, name) for name in names]


def _unit_count(module: nn.Module, name: str) -> int:
    for attribute in ("out_features", "out_channels", "num_features", "hidden_size"):
        if hasattr(module, attribute):
            return int(getattr(module, attribute))
    raise ValueError(f"cannot tell how many units layer {name!r} has; pass units= to say which units to remove")


# ------------------------------------------------------------------------------------------------- kinds of damage

def remove_units(model: nn.Module, group: str, proportion: Optional[float] = None, number: Optional[int] = None,
                 units: Optional[Iterable[int]] = None, seed: Seed = None) -> Lesion:
    """Remove units, so that they send nothing to other units.

    In a CONNECT network, `group` is a group's name and removed units are held at activation 0. In an ordinary PyTorch
    model, `group` is the name of a layer and its outputs for the removed units are set to 0 (see the module notes:
    for an `nn.Linear` layer, that is the net input).

    Give one of: `proportion` of the units, a `number` of units, or the indices of the `units` to remove. Units are
    chosen at random from those not already removed by another lesion.
    """
    if isinstance(model, Network):
        if group not in model.groups:
            raise ValueError(f"no group called {group!r}")
        size = model.groups[group].size
        existing = model.unit_masks.get(group, [])
    else:
        try:
            module = model.get_submodule(group)
        except AttributeError:
            raise ValueError(f"no layer called {group!r} in the model") from None
        try:
            size = _unit_count(module, group)
        except ValueError:
            if units is None:
                raise
            size = None  # unknown (e.g. an activation layer): the hook uses the size of the layer's output
        existing = [m for (mod, m) in _PLAIN_UNIT_MASKS.setdefault(model, []) if mod is module]
    if units is not None:
        if proportion is not None or number is not None:
            raise ValueError("give units= on its own, without proportion= or number=")
        chosen = torch.as_tensor(list(units), dtype=torch.long)
        if size is not None and len(chosen) and not (0 <= chosen.min() and chosen.max() < size):
            raise ValueError(f"unit indices must be between 0 and {size - 1}")
        size_known = size is not None
        size = size if size_known else int(chosen.max()) + 1
    else:
        size_known = True
        alive = torch.ones(size)
        for mask in existing:
            alive = alive * mask
        candidates = torch.nonzero(alive).flatten()
        n = _count(proportion, number, len(candidates), f"units from {group!r}")
        chosen = candidates[torch.randperm(len(candidates), generator=_generator(seed))[:n]].sort().values
    mask = torch.ones(size)
    mask[chosen] = 0
    summary = f"remove_units {group!r}: {len(chosen)} units" + (f" of {size}" if size_known else "")

    if isinstance(model, Network):
        model.unit_masks.setdefault(group, []).append(mask)
        return Lesion(model, "remove_units", group, chosen.tolist(), [lambda: model.unit_masks[group].remove(mask)],
                      summary)

    if isinstance(module, nn.Linear):
        warnings.warn(f"{group!r} is an nn.Linear layer, so its outputs are net inputs: the removed units' net input "
                      "will be 0, and an activation function applied afterwards (e.g. a sigmoid, giving 0.5) can "
                      "still make them active. See the notes in connect.damage.", stacklevel=2)
    channel_dim = 1 if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) else -1

    def hook(_module, _inputs, output):
        keep = torch.ones(output.shape[channel_dim], dtype=output.dtype, device=output.device)
        keep[chosen] = 0
        shape = [1] * output.dim()
        shape[channel_dim] = -1
        return output * keep.reshape(shape)

    handle = module.register_forward_hook(hook)
    entry = (module, mask)
    _PLAIN_UNIT_MASKS[model].append(entry)

    def undo():
        handle.remove()
        _PLAIN_UNIT_MASKS[model].remove(entry)
    return Lesion(model, "remove_units", group, chosen.tolist(), [undo], summary)


def remove_connections(model: nn.Module, projections=None, proportion: Optional[float] = None,
                       number: Optional[int] = None, seed: Seed = None) -> Lesion:
    """Remove connections at random: they are set to 0 and get no gradient.

    Args:
        projections: a projection ('hidden->phonology') or, for an ordinary PyTorch model, a layer ('hidden'); or a
            list of them; or None for all of them.
        proportion: the proportion of each projection's connections to remove (or give `number` instead).
    Connections are chosen from those that exist and have not already been removed, separately for each projection.
    """
    targets = _weight_targets(model, projections)
    generator = _generator(seed)
    kept = {}
    for target in targets:
        candidates = torch.nonzero(target.present().flatten()).flatten()
        n = _count(proportion, number, len(candidates), f"connections from {target.name!r}")
        removed = candidates[torch.randperm(len(candidates), generator=generator)[:n]]
        keep = torch.ones(target.shape.numel())
        keep[removed] = 0
        kept[target.name] = keep.reshape(target.shape)
    steps = [target.add(_Remove(kept[target.name])) for target in targets]
    total = sum(int((k == 0).sum()) for k in kept.values())
    names = [t.name for t in targets]
    return Lesion(model, "remove_connections", names, kept, steps, f"remove_connections {names}: {total} connections")


def weight_noise(model: nn.Module, sd: float, projections=None, seed: Seed = None) -> Lesion:
    """Add Gaussian noise with standard deviation `sd` to the weights of some projections or layers (None: all).

    The noise is drawn once, when the lesion is made, so the damaged model is the same every time it runs.
    Connections that do not exist (masked out or removed by an earlier lesion) stay at 0.
    """
    targets = _weight_targets(model, projections)
    generator = _generator(seed)
    noise = {t.name: sd * torch.randn(t.shape, generator=generator) * t.present() for t in targets}
    steps = [t.add(lambda w, n=noise[t.name]: w + n.to(w)) for t in targets]
    names = [t.name for t in targets]
    return Lesion(model, "weight_noise", names, noise, steps, f"weight_noise sd={sd} on {names}")


def scale_weights(model: nn.Module, factor: float, projections=None) -> Lesion:
    """Multiply the weights of some projections or layers (None: all of them) by `factor`, e.g. 0.5 to halve them."""
    targets = _weight_targets(model, projections)
    steps = [t.add(lambda w: w * factor) for t in targets]
    names = [t.name for t in targets]
    return Lesion(model, "scale_weights", names, factor, steps, f"scale_weights x{factor} on {names}")


def undo_all(model: nn.Module) -> None:
    """Undo every lesion currently applied to the model."""
    for lesion in reversed(list(lesions(model))):
        lesion.undo()


# ------------------------------------------------------------------------------------------------- experiments

def sweep(model: nn.Module, damage: Callable[[nn.Module, float], Lesion], levels: Iterable[float], measure: Callable,
          repeats: int = 1, seed: int = 0):
    """Damage the model at each level, `repeats` times, measure it each time, and undo the damage.

    Args:
        damage: a function (model, level) -> Lesion, e.g.
            `lambda net, level: connect.damage.remove_units(net, 'hub', proportion=level)`.
        levels: the damage levels to try.
        measure: a function (model) -> a number, or a dict of numbers (one column each). It runs without gradients.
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
                lesion = damage(model, level)
                try:
                    with torch.no_grad():
                        result = measure(model)
                finally:
                    lesion.undo()
            row = {"level": level, "repeat": repeat}
            row.update(result if isinstance(result, dict) else {"measure": result})
            rows.append(row)
    return pd.DataFrame(rows)
