"""Fragments: a molecule graph split into its fragments, and graphs combined into one.

Every function builds its result through a constructor (P36), so the result is
normalized and validated.
"""

from typing import Any

from ._model import GraphError
from ._reaction import _relabel_ls
from ._stereo import Stereo
from ._types import (
    Fragment,
    MolGraph,
    StereoMolGraph,
    _relabel_fragments,
    _site,
    _stereo_fields,
)


def split[G: MolGraph | StereoMolGraph](gra: G, /) -> list[G]:
    """One connected graph per fragment, in the order of `fragments`.

    Graph k numbers its atoms from 0 in their order in `gra`, so atom j of graph k is
    atom `gra.fragments[k].atoms[j]` of `gra`. It has the fragment's charge and spin,
    and its LS.

    >>> g = MolGraph(
    ...     symbols=["O", "H", "H"], bonds=[(0, 1)], spin=2,
    ...     fragments=[Fragment(atoms=[0, 1], charge=0, spin=1),
    ...                Fragment(atoms=[2], charge=0, spin=1)],
    ... )
    >>> split(g)
    [MolGraph(symbols=('O', 'H'), bonds=((0, 1),), charge=0, spin=1),
     MolGraph(symbols=('H',), bonds=(), charge=0, spin=1)]
    """
    lss = (
        [*gra.atom_stereo, *gra.bond_stereo] if isinstance(gra, StereoMolGraph) else []
    )
    graphs = []
    for fragment in gra.fragments:
        new = [-1] * len(gra.symbols)  # new[old atom] = its index in the fragment
        for k, i in enumerate(fragment.atoms):
            new[i] = k
        data: dict[str, Any] = {
            "symbols": [gra.symbols[i] for i in fragment.atoms],
            "bonds": [(new[i], new[j]) for i, j in gra.bonds if new[i] >= 0],
            "charge": fragment.charge,
            "spin": fragment.spin,
        }
        if isinstance(gra, StereoMolGraph):
            mine = [ls for ls in lss if new[_any_atom(ls)] >= 0]
            data |= _stereo_fields(
                (_relabel_ls(ls, new) for ls in mine), reaction=False
            )
        graphs.append(type(gra)(**data))
    return graphs


def combine[G: (MolGraph, StereoMolGraph)](*graphs: G, spin: int | None = None) -> G:
    """One graph of connected graphs, the atoms of each following those of the last.

    Each graph is a fragment, with its charge and spin, and its LS. The charge is
    their sum. The spin is `spin`, or if that is None the one total the fragment spins
    can couple to (ADR 0001). `combine(*split(g), spin=g.spin)` is `g` up to `relabel`.

    >>> oh = MolGraph(symbols=["O", "H"], bonds=[(0, 1)])
    >>> h = MolGraph(symbols=["H"], bonds=[])
    >>> combine(oh, h, spin=2).fragments
    (Fragment(atoms=(0, 1), charge=0, spin=1), Fragment(atoms=(2,), charge=0, spin=1))

    Raises:
        GraphError: If there are none, they are not all `MolGraph`s or all
            `StereoMolGraph`s, one is disconnected, or `spin` is None and
            the fragment spins couple to several totals, or `spin` isn't one of them.
    """
    if not graphs:
        msg = "Give at least one graph to combine"
        raise GraphError(msg)
    kind = type(graphs[0])
    if not all(type(gra) is kind for gra in graphs):
        names = [type(gra).__name__ for gra in graphs]
        msg = f"Expected all MolGraphs or all StereoMolGraphs, got {names}"
        raise GraphError(msg)
    symbols: list[str] = []
    bonds: list[tuple[int, int]] = []
    fragments: list[Fragment] = []
    lss: list[Stereo] = []
    for k, gra in enumerate(graphs):
        if len(gra.fragments) != 1:
            msg = f"Graph {k} has {len(gra.fragments)} fragments; give connected graphs"
            raise GraphError(msg)
        start = len(symbols)
        new = [start + i for i in range(len(gra.symbols))]
        symbols.extend(gra.symbols)
        bonds.extend((new[i], new[j]) for i, j in gra.bonds)
        fragments.extend(_relabel_fragments(gra.fragments, new))
        if isinstance(gra, StereoMolGraph):
            lss.extend(
                _relabel_ls(ls, new) for ls in (*gra.atom_stereo, *gra.bond_stereo)
            )
    data: dict[str, Any] = {"symbols": symbols, "bonds": bonds, "fragments": fragments}
    if spin is not None:
        data["spin"] = spin
    if kind is StereoMolGraph:
        data |= _stereo_fields(lss, reaction=False)
    return kind(**data)


# Helpers


def _any_atom(ls: Stereo) -> int:
    """An atom of the LS's site (its centre, or an end of its bond)."""
    site = _site(ls)
    return site if isinstance(site, int) else site[0]
