"""Loss functions for CONNECT networks.

Targets can leave some units or ticks without a target: NaN in a target for `mse` and `bce`, and -1 in a target for
`cross_entropy`. Those places add nothing to the loss and send back no error.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["mse", "bce", "cross_entropy"]


def _masked(target: torch.Tensor, output: torch.Tensor):
    target = torch.as_tensor(target, dtype=output.dtype, device=output.device)
    if target.shape != output.shape:
        raise ValueError(f"target has shape {tuple(target.shape)} but the output has shape {tuple(output.shape)}")
    has_target = ~torch.isnan(target)
    if not has_target.any():
        raise ValueError("the target is NaN everywhere: there is nothing to learn")
    return output[has_target], target[has_target]


def mse(output: torch.Tensor, target) -> torch.Tensor:
    """Mean squared error over the places that have a target (NaN in `target` means no target)."""
    output, target = _masked(target, output)
    return F.mse_loss(output, target)


def bce(output: torch.Tensor, target) -> torch.Tensor:
    """Binary cross-entropy for activations between 0 and 1 (e.g. sigmoid units), over the places that have a target.

    `output` is the units' activations, not their net inputs. Activations are kept a hair away from 0 and 1, so that
    a saturated unit still gets a finite loss.
    """
    output, target = _masked(target, output)
    eps = 1e-7
    return F.binary_cross_entropy(output.clamp(eps, 1 - eps), target)


def cross_entropy(output: torch.Tensor, target) -> torch.Tensor:
    """Cross-entropy for choosing one of a group's units (e.g. which letter), over the places that have a target.

    Args:
        output: net inputs or linear activations ("logits") of shape (..., units), e.g. (batch, ticks, units).
        target: the index of the correct unit at each place, shape (...), e.g. (batch, ticks); -1 means no target.
    """
    target = torch.as_tensor(target, dtype=torch.long, device=output.device)
    if target.shape != output.shape[:-1]:
        raise ValueError(f"target has shape {tuple(target.shape)}; for an output of shape {tuple(output.shape)} it "
                         f"should be {tuple(output.shape[:-1])}")
    if not (target != -1).any():
        raise ValueError("the target is -1 everywhere: there is nothing to learn")
    return F.cross_entropy(output.reshape(-1, output.shape[-1]), target.reshape(-1), ignore_index=-1)
