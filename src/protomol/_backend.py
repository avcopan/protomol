"""Conversion to and from stereomolgraph, the back end (P3, P7).

Every graph type goes to the back end (`to_smg`); only species come back (`from_smg`).

The only module that imports `protomol._vendor.stereomolgraph`; its types never leave
this module's private functions. Atom ids are the same ints in both, and the LS kinds
map 1:1 by name. A change's slots map to stereomolgraph's `Change`: `reactant` to
`BROKEN`, `product` to `FORMED` and `ts` to `FLEETING`.

stereomolgraph can't hold a chain LS (a cumulated chain), so `to_smg` drops one with a
warning. Where protomol fills the gap (P92), `chain_items` holds what was dropped:
`vf2pp` keeps only the maps that carry it onto the other graph's.

stereomolgraph has no fragments either. `matchable` folds each atom's fragment charge
and spin into its colour, so `vf2pp` matches atoms only between fragments of equal
values; `canon_numbering` and `automorphisms` don't see them, and `canonical_form`
breaks the tie (ADR 0001).
"""

import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._reaction import _relabel_ls, _relabel_slot
from ._stereo import (
    AtropBond,
    Octahedral,
    PlanarBond,
    SquarePlanar,
    Stereo,
    StereoChange,
    Tetrahedral,
    TrigonalBipyramidal,
)
from ._types import (
    AnyGraph,
    Fragment,
    MolGraph,
    ReactionGraph,
    StereoMolGraph,
    StereoReactionGraph,
)
from ._vendor.stereomolgraph import stereodescriptors as smg_ls
from ._vendor.stereomolgraph.algorithms.canon import canon_atom_num
from ._vendor.stereomolgraph.algorithms.circular import (
    color_refine_crg,
    color_refine_mg,
    color_refine_scrg,
    color_refine_smg,
    label_hash,
    numpy_int_multiset_hash,
)
from ._vendor.stereomolgraph.algorithms.isomorphism import vf2pp_all_isomorphisms
from ._vendor.stereomolgraph.graphs.crg import CondensedReactionGraph as _SmgCRG
from ._vendor.stereomolgraph.graphs.mg import MolGraph as _SmgMG
from ._vendor.stereomolgraph.graphs.scrg import (
    StereoCondensedReactionGraph as _SmgSCRG,
)
from ._vendor.stereomolgraph.graphs.smg import StereoMolGraph as _SmgSMG
from ._vendor.stereomolgraph.periodic_table import SYMBOLS

# protomol LS class → stereomolgraph LS class, matched by name
_LS_KINDS: tuple[type[Stereo], ...] = (
    Tetrahedral,
    SquarePlanar,
    TrigonalBipyramidal,
    Octahedral,
    PlanarBond,
    AtropBond,
)
_TO_SMG_LS: dict[type[Stereo], Any] = {
    cls: getattr(smg_ls, cls.__name__) for cls in _LS_KINDS
}
_FROM_SMG_LS: dict[Any, type[Stereo]] = {
    getattr(smg_ls, cls.__name__): cls for cls in _LS_KINDS
}


# What `to_smg` drops: a chain LS, or a stereo change with one in a slot (P92)
type ChainItem = PlanarBond | AtropBond | StereoChange


def to_smg(gra: AnyGraph, /) -> Any:  # noqa: ANN401  (stereomolgraph is untyped here)
    """The stereomolgraph graph of `gra` (of the matching type).

    A chain LS is dropped with a warning: stereomolgraph can't hold one.
    """
    reaction = isinstance(gra, ReactionGraph | StereoReactionGraph)
    stereo = isinstance(gra, StereoMolGraph | StereoReactionGraph)
    cls: Any = {
        (False, False): _SmgMG,
        (False, True): _SmgSMG,
        (True, False): _SmgCRG,
        (True, True): _SmgSCRG,
    }[reaction, stereo]
    smg = cls()
    for i, symbol in enumerate(gra.symbols):
        smg.add_atom(i, symbol)
    _add_bonds(smg, gra)
    if isinstance(gra, StereoMolGraph | StereoReactionGraph):
        _add_stereo(smg, gra)
    return smg


def from_smg(
    smg: Any,  # noqa: ANN401  (stereomolgraph is untyped here)
    *,
    charge: int,
    spin: int | None,
    fragments: Sequence[Fragment],
) -> StereoMolGraph:
    """The protomol graph of a stereomolgraph species graph, whose atoms are 0 to n - 1.

    Only species come back from the back end: protomol builds its reaction graphs
    itself (`reaction_graph`), and hands them to the back end only for results. A
    `spin` of None is inferred from the fragments, if they allow only one.

    Raises:
        ValueError: If the atoms are not 0 to n - 1 or an LS is of a kind protomol
            doesn't have (pydantic's `ValidationError` for an invalid graph is a
            `ValueError` too).
    """
    atoms = sorted(smg.atoms)
    if atoms != list(range(len(atoms))):
        msg = f"stereomolgraph atoms must be 0 to n - 1, got {atoms}"
        raise ValueError(msg)
    data: dict[str, Any] = {
        "symbols": [SYMBOLS[smg.get_atom_type(i)] for i in atoms],
        "bonds": [tuple(bond) for bond in smg.bonds],
        "atom_stereo": [_from_smg_ls(ls) for ls in smg.atom_stereo.values()],
        "bond_stereo": [_from_smg_ls(ls) for ls in smg.bond_stereo.values()],
        "charge": charge,
        "fragments": fragments,
    }
    if spin is not None:
        data["spin"] = spin
    return StereoMolGraph(**data)


def canon_numbering(gra: AnyGraph, /) -> tuple[int, ...]:
    """A canonical atom order: canonical atom k is atom `order[k]` of `gra` (P22).

    The back-end's `canon_atom_num` on `to_smg(gra)`, as stereomolgraph gives it (P45).
    A chain LS isn't seen by the numbering (`to_smg` drops it), so two numberings of a
    graph with one may differ by an automorphism of the rest that moves it;
    `canonical_form` breaks that tie (P92).
    """
    if not gra.symbols:
        return ()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # to_smg drops the chain LS (P92)
        smg = to_smg(gra)
    numbers = canon_atom_num(smg)
    return tuple(sorted(numbers, key=numbers.__getitem__))


@dataclass(frozen=True)
class Matchable:
    """A graph ready for VF2++: its back-end graph and colour refinement, built once."""

    smg: Any
    colors: Any  # the back-end's colour array (one int per atom)
    stereo: bool
    reaction: bool
    graph: AnyGraph  # for its chain LS, which `smg` doesn't hold (P92)
    chains: frozenset[ChainItem]  # `chain_items(graph)`

    @property
    def fingerprint(self) -> int:
        """The multiset hash of the colours (the back-end's `__hash__`).

        Equal for isomorphic graphs; unequal graphs may collide. Not a canonical form.
        """
        if not len(self.colors):
            return 0
        return int(numpy_int_multiset_hash(self.colors))


def matchable(gra: AnyGraph, /, *, fragment_values: bool = True) -> Matchable:
    """`gra` prepared for `vf2pp`, with the labels the back-end's `__eq__` uses.

    With `fragment_values`, each atom's label also holds its fragment's charge and spin.
    """
    reaction = isinstance(gra, ReactionGraph | StereoReactionGraph)
    stereo = isinstance(gra, StereoMolGraph | StereoReactionGraph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # to_smg drops the chain LS, kept in `chains`
        smg = to_smg(gra)
    if not gra.symbols:
        colors: Any = ()
    else:
        refine = {
            (False, False): color_refine_mg,
            (False, True): color_refine_smg,
            (True, False): color_refine_crg,
            (True, True): color_refine_scrg,
        }[reaction, stereo]
        labels = ("atom_type", "reaction") if reaction else ("atom_type",)
        atom_labels = label_hash(smg, atom_labels=labels)
        if fragment_values and isinstance(gra, MolGraph | StereoMolGraph):
            atom_labels = _with_fragment_values(atom_labels, gra)
        colors = refine(smg, atom_labels=atom_labels)
    return Matchable(
        smg=smg,
        colors=colors,
        stereo=stereo,
        reaction=reaction,
        graph=gra,
        chains=chain_items(gra),
    )


def vf2pp(first: Matchable, second: Matchable) -> tuple[int, ...] | None:
    """One isomorphism `m` with atom k of `second` = atom `m[k]` of `first`, or None.

    The back-end's `vf2pp_all_isomorphisms`, comparing the LS (stereo types) and the
    stereo changes (`StereoReactionGraph`), as the back-end's `__eq__` does. Breaking
    and forming bonds take part through the colours. The back-end doesn't see a chain
    LS, so a map is kept only if it also carries `first`'s chain items onto
    `second`'s (P92).
    """
    if len(first.colors) != len(second.colors):
        return None
    if len(first.chains) != len(second.chains):
        return None
    if not len(first.colors):
        return ()
    for atom_map in _maps(first, second):
        if chain_items(first.graph, atom_map) == second.chains:
            return atom_map
    return None


def automorphisms(gra: AnyGraph, /) -> Iterator[tuple[int, ...]]:
    """The automorphisms of `gra` without its chain LS and fragment values (atom maps).

    The back-end's VF2++ of the graph onto itself, comparing what `vf2pp` compares
    except the chain LS and the fragments' charges and spins, so `relabel(gra, m)`
    differs from `gra` at most in its chain items and fragments. The maps are
    `relabel`'s.
    """
    match = matchable(gra, fragment_values=False)
    if not len(match.colors):
        yield ()
        return
    yield from _maps(match, match)


def _with_fragment_values(labels: Any, gra: MolGraph | StereoMolGraph) -> Any:  # noqa: ANN401  (numpy)
    """Each atom's label combined with its fragment's charge and spin."""
    values = [(0, 0)] * len(gra.symbols)
    for fragment in gra.fragments:
        for i in fragment.atoms:
            values[i] = (fragment.charge, fragment.spin)
    combined = [
        hash((int(label), *value)) for label, value in zip(labels, values, strict=True)
    ]
    return np.array(combined, dtype=np.int64)


def _maps(first: Matchable, second: Matchable) -> Iterator[tuple[int, ...]]:
    """Every back-end isomorphism, as atom maps, the chain LS not compared."""
    for iso in vf2pp_all_isomorphisms(
        first.smg,
        second.smg,
        atom_labels=(first.colors, second.colors),
        stereo=first.stereo,
        stereo_change=first.stereo and first.reaction,
        subgraph=False,
    ):
        inverse = {b: a for a, b in iso.items()}
        yield tuple(inverse[k] for k in range(len(inverse)))


def chain_items(
    gra: AnyGraph, /, atom_map: Sequence[int] | None = None
) -> frozenset[ChainItem]:
    """What `to_smg` drops: the chain LS, and the stereo changes with one in a slot.

    With `atom_map`, those of `relabel(gra, atom_map)`, without relabelling the rest
    of the graph. Empty for a graph without stereo fields.
    """
    if not isinstance(gra, StereoMolGraph | StereoReactionGraph):
        return frozenset()
    new = list(range(len(gra.symbols)))
    if atom_map is not None:
        for k, i in enumerate(atom_map):
            new[i] = k
    items: set[ChainItem] = {_relabel_ls(ls, new) for ls in gra.bond_stereo if ls.chain}
    if isinstance(gra, StereoReactionGraph):
        items.update(
            StereoChange(
                reactant=_relabel_slot(c.reactant, new),
                product=_relabel_slot(c.product, new),
                ts=_relabel_slot(c.ts, new),
            )
            for c in gra.stereo_changes
            if any(_is_chain_ls(s) for s in (c.reactant, c.product, c.ts))
        )
    return frozenset(items)


def _is_chain_ls(ls: object) -> bool:
    return isinstance(ls, PlanarBond | AtropBond) and bool(ls.chain)


def _add_bonds(smg: Any, gra: AnyGraph) -> None:  # noqa: ANN401
    if isinstance(gra, MolGraph | StereoMolGraph):
        for bond in gra.bonds:
            smg.add_bond(*bond)
        return
    breaking, forming = set(gra.breaking), set(gra.forming)
    for bond in gra.bonds:
        if bond in breaking:
            smg.add_broken_bond(*bond)
        elif bond in forming:
            smg.add_formed_bond(*bond)
        else:
            smg.add_bond(*bond)


def _add_stereo(smg: Any, gra: StereoMolGraph | StereoReactionGraph) -> None:  # noqa: ANN401
    for ls in (*gra.atom_stereo, *gra.bond_stereo):
        smg_ls_ = _to_smg_ls(ls)
        if smg_ls_ is None:
            continue
        if isinstance(ls, PlanarBond | AtropBond):
            smg.set_bond_stereo(smg_ls_)
        else:
            smg.set_atom_stereo(smg_ls_)
    if isinstance(gra, StereoReactionGraph):
        for change in gra.stereo_changes:
            _set_change(smg, change)


def _to_smg_ls(ls: Stereo) -> Any:  # noqa: ANN401
    """The stereomolgraph LS, or None (with a warning) for a chain LS."""
    if isinstance(ls, PlanarBond | AtropBond) and ls.chain:
        warnings.warn(
            f"stereomolgraph can't hold a chain LS; dropped {ls}",
            stacklevel=3,
        )
        return None
    return _TO_SMG_LS[type(ls)](ls.atoms, ls.parity)


def _from_smg_ls(ls: Any) -> Stereo:  # noqa: ANN401
    cls = _FROM_SMG_LS.get(type(ls))
    if cls is None:
        msg = f"protomol has no LS kind for {ls!r}"
        raise ValueError(msg)
    return cls(atoms=ls.atoms, parity=ls.parity)


def _set_change(smg: Any, change: StereoChange) -> None:  # noqa: ANN401
    slots = {
        "broken": change.reactant,
        "formed": change.product,
        "fleeting": change.ts,
    }
    smg_slots = {name: _to_smg_ls(ls) for name, ls in slots.items() if ls is not None}
    smg_slots = {name: ls for name, ls in smg_slots.items() if ls is not None}
    if not smg_slots:
        return
    some = next(ls for ls in slots.values() if ls is not None)
    if isinstance(some, PlanarBond | AtropBond):
        smg.set_bond_stereo_change(**smg_slots)
    else:
        smg.set_atom_stereo_change(**smg_slots)
