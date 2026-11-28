"""Flexibility and the symmetry number (Phase 4, P83-P90).

`rings` and `reacting_core` read only the topology, so they take any graph. A
reaction graph is read on its condensed graph (every bond, breaking and forming too).
"""

import networkx as nx

from ._ts import _reacting_core
from ._types import AnyGraph, ReactionGraph, StereoReactionGraph, _nx


def rings(g: AnyGraph) -> list[tuple[int, ...]]:
    """The rings of a graph: a minimum cycle basis (SSSR), sorted (P85).

    Each ring is in cycle order, from its lowest atom toward the lower of that atom's
    two ring neighbours. A reaction graph's rings are its condensed graph's, so a
    cyclic TS has its ring. Rings are fluxional in v1 (P88): no LS holds a ring's
    conformer.

    >>> from protomol import from_smiles
    >>> rings(from_smiles("C1CCCCC1"))
    [(0, 1, 2, 3, 4, 5)]
    >>> rings(from_smiles("CC"))
    []
    """
    nxg = _nx(g)
    return sorted(_cycle_order(nxg.subgraph(c)) for c in nx.minimum_cycle_basis(nxg))


def _cycle_order(ring: nx.Graph) -> tuple[int, ...]:
    """A chordless ring's atoms, from the lowest toward its lower neighbour."""
    start = min(ring)
    order = [start, min(ring[start])]
    while len(order) < len(ring):
        (nxt,) = (a for a in ring[order[-1]] if a != order[-2])
        order.append(nxt)
    return tuple(order)


def reacting_core(g: ReactionGraph | StereoReactionGraph) -> frozenset[int]:
    """The atoms CREST holds at a TS: those of the breaking and forming bonds (P67).

    For a channel with no bond change (a rotation, an inversion), the atoms of its
    changing sites: a bond's two ends, or an inverting centre.

    >>> from protomol import from_smiles, ts_graphs
    >>> sn2, _ = ts_graphs(from_smiles("CBr.[I-]"), from_smiles("CI.[Br-]"))
    >>> sorted(reacting_core(sn2))
    [0, 1, 2]

    Raises:
        TypeError: If `g` is not a reaction graph.
    """
    if not isinstance(g, ReactionGraph | StereoReactionGraph):
        msg = f"reacting_core takes a reaction graph, got {g!r}"
        raise TypeError(msg)
    return _reacting_core(g)
