"""Ready-made networks. Each function returns an ordinary `Network`: print it to see its groups and projections, and
change it as you like."""

from __future__ import annotations

import math
from typing import Optional

from .network import Network

__all__ = ["pmsp"]


def pmsp(hidden: int = 100, dt: float = 0.2, cleanup: Optional[int] = None, initial: float = 0.2,
         graphemes: int = 105, phonemes: int = 61) -> Network:
    """The attractor network of Plaut, McClelland, Seidenberg and Patterson (1996), simulation 3.

    Groups: 'orthography' (the input), 'hidden' and 'phonology'. Projections, as in the original simulation:
    orthography -> hidden, hidden -> phonology, phonology -> hidden, and phonology -> phonology (every phoneme unit
    to every other and to itself). Hidden and phonology units are logistic and average their net input over time
    (`integrate='net'`, PMSP's equation 15).

    Args:
        hidden: the number of hidden units (100 in the paper).
        dt: the time step (0.2 in training in the paper).
        cleanup: if given, the number of units in an extra 'cleanup' group connected both ways with phonology,
            as in the older TensorFlow `connectionist` package. None (the default) leaves it out, as in the paper.
        initial: the activation that hidden, phonology and cleanup units start at (0.2 in the paper's training).
        graphemes, phonemes: the sizes of the orthography and phonology groups (105 and 61 for the PMSP materials,
            see `connect.datasets.load_pmsp`).
    """
    start = math.log(initial / (1 - initial))  # the net input that gives that activation
    net = Network(dt=dt)
    net.add_group("orthography", graphemes, bias=False)
    net.add_group("hidden", hidden, integrate="net", initial=start)
    net.add_group("phonology", phonemes, integrate="net", initial=start)
    net.connect("orthography", "hidden")
    net.connect("hidden", "phonology", bidirectional=True)
    net.connect("phonology", "phonology")
    if cleanup:
        net.add_group("cleanup", cleanup, integrate="net", initial=start)
        net.connect("phonology", "cleanup", bidirectional=True)
    return net
