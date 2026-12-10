"""Loss functions for CONNECT networks.

Targets can leave some units or ticks without a target: NaN in a target for `mse` and `bce`, and -1 in a target for
`cross_entropy`. Those places add nothing to the loss and send back no error.

Every loss takes an optional `weight`: one number per example (the first dimension), which scales that example's
error. PMSP (1996), for instance, scaled each word's error by its frequency. The loss is the weighted sum of the errors
divided by the number of places that have a target, so with every weight 1 it is the ordinary mean.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

__all__ = ["mse", "bce", "cross_entropy"]


def _reduce(errors: torch.Tensor, has_target: torch.Tensor, weight) -> torch.Tensor:
    if not has_target.any():
        raise ValueError("there is no target anywhere: there is nothing to learn")
    errors = torch.where(has_target, errors, torch.zeros((), dtype=errors.dtype, device=errors.device))
    if weight is not None:
        weight = torch.as_tensor(weight, dtype=errors.dtype, device=errors.device)
        if weight.shape != errors.shape[:1]:
            raise ValueError(f"weight must have one number per example, shape ({errors.shape[0]},); "
                             f"got {tuple(weight.shape)}")
        errors = errors * weight.reshape(-1, *[1] * (errors.dim() - 1))
    return errors.sum() / has_target.sum()


def _check(output: torch.Tensor, target):
    target = torch.as_tensor(target, dtype=output.dtype, device=output.device)
    if target.shape != output.shape:
        raise ValueError(f"target has shape {tuple(target.shape)} but the output has shape {tuple(output.shape)}")
    has_target = ~torch.isnan(target)
    return torch.nan_to_num(target, nan=0.0), has_target


def mse(output: torch.Tensor, target, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Mean squared error over the places that have a target (NaN in `target` means no target)."""
    target, has_target = _check(output, target)
    return _reduce((output - target) ** 2, has_target, weight)


def bce(output: torch.Tensor, target, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Binary cross-entropy for activations between 0 and 1 (e.g. sigmoid units), over the places that have a target.

    `output` is the units' activations, not their net inputs. Activations are kept a hair away from 0 and 1, so that
    a saturated unit still gets a finite loss.
    """
    target, has_target = _check(output, target)
    eps = 1e-7
    errors = F.binary_cross_entropy(output.clamp(eps, 1 - eps), target, reduction="none")
    return _reduce(errors, has_target, weight)


def cross_entropy(output: torch.Tensor, target, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Cross-entropy for choosing one of a group's units (e.g. which letter), over the places that have a target.

    Args:
        output: net inputs or linear activations ("logits") of shape (..., units), e.g. (batch, ticks, units).
        target: the index of the correct unit at each place, shape (...), e.g. (batch, ticks); -1 means no target.
    """
    target = torch.as_tensor(target, dtype=torch.long, device=output.device)
    if target.shape != output.shape[:-1]:
        raise ValueError(f"target has shape {tuple(target.shape)}; for an output of shape {tuple(output.shape)} it "
                         f"should be {tuple(output.shape[:-1])}")
    has_target = target != -1
    errors = F.cross_entropy(output.movedim(-1, 1), target.clamp(min=0), reduction="none") \
        if output.dim() > 1 else F.cross_entropy(output, target.clamp(min=0), reduction="none")
    return _reduce(errors, has_target, weight)
