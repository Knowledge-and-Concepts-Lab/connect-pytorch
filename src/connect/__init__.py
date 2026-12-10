"""CONNECT: Contemporary Neural Networks for Engaging Cognitive Theory."""

from . import damage, datasets, losses, models
from .network import Group, Network, Projection, Trace

__version__ = "0.0.1"

__all__ = ["Network", "Group", "Projection", "Trace", "damage", "datasets", "losses", "models"]
