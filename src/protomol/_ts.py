"""TS sites: the reacting core of a reaction graph and the LS it touches (P67).

The reacting core is the atoms in a breaking or forming bond; for a channel with no
bond change, the atoms of its changing sites (a bond's two ends, or an inverting
centre). A TS site is an LS with an atom in the core: an atom LS centred there, or a
bond LS with an end there. It is the same "touched" test `ts_graphs` uses (P41).
"""

import functools
import itertools
import warnings

import numpy as np

from ._lewis import _lewis_from_fields
from ._stereo import (
    AtropBond,
    OInt,
    PlanarBond,
    Stereo,
    StereoChange,
    Tetrahedral,
    TrigonalBipyramidal,
    isomers,
    site,
)
from ._types import (
    Fragment,
    ReactionGraph,
    StereoReactionGraph,
    _Site,
    _site,
    _site_key,
    with_stereo,
)
from ._vendor.stereomolgraph.coords import handedness


def _reacting_core(gra: ReactionGraph | StereoReactionGraph) -> frozenset[int]:
    """The atoms in a breaking or forming bond, else those of the changing sites.

    >>> from protomol import from_smiles, ts_graphs
    >>> sn2, _ = ts_graphs(from_smiles("CBr.[I-]"), from_smiles("CI.[Br-]"))
    >>> sorted(_reacting_core(sn2))
    [0, 1, 2]
    """
    core = {atom for bond in (*gra.breaking, *gra.forming) for atom in bond}
    if core or not isinstance(gra, StereoReactionGraph):
        return frozenset(core)
    return frozenset(
        atom for change in gra.stereo_changes for atom in _site_atoms(_site(change))
    )


def _ts_sites(gra: StereoReactionGraph) -> tuple[_Site, ...]:
    r"""The sites of the LS and changes with an atom in the reacting core, sorted.

    >>> from protomol import from_smiles, ts_graphs
    >>> (rotation,) = ts_graphs(from_smiles(r"C/C=C\C"), from_smiles("C/C=C/C"))
    >>> _ts_sites(rotation)
    ((1, 2),)
    """
    core = _reacting_core(gra)
    sites = {
        _site(item)
        for item in (*gra.atom_stereo, *gra.bond_stereo, *gra.stereo_changes)
    }
    return tuple(
        sorted(
            (s for s in sites if any(a in core for a in _site_atoms(s))),
            key=_site_key,
        )
    )


def _site_atoms(site: _Site) -> tuple[int, ...]:
    """The centre, or a bond's two ends."""
    return (site,) if isinstance(site, int) else site


def _ts_slot(change: StereoChange, gra: StereoReactionGraph) -> list[Stereo | None]:
    """The `ts` slot configurations of a change at a TS site, one per channel (P70).

    The first rule that applies:
    - r and p equal: that LS.
    - One side only: its LS (still pyramidal or planar at the TS, or the attacked face
      or the forming double bond the TS fixes), unless the other side has a triple
      bond there: then the LS undetermined (a bifurcation: the configuration is set
      after the TS). Both directions give one TS slot.
    - A `Tetrahedral` centre that swaps one neighbour (or a lone pair) for another,
      breaking one bond and forming the other: with inversion, a
      `TrigonalBipyramidal` with the leaving and attacking atoms axial (backside);
      with retention, the `Tetrahedral` with None where the two meet (frontside, a
      1,2-shift, a proton leaving a lone pair; P71 as amended by P80); that
      `Tetrahedral` undetermined if a side is.
    - With no bond change, a `PlanarBond` (not a chain): an `AtropBond` on r's atoms,
      both parities (the mirror-image twisted TSs, P39); a lone-pair centre: None
      (planar at the TS).
    - A `PlanarBond` end (not a chain) that swaps one substituent for another, breaking
      one bond and forming the other (P95): with retention (the two sides agree with
      None at the swapped place), that `PlanarBond` with None there; undetermined if
      a side is. Otherwise (an in-plane inversion) the fallback below, open by rule.
    - Else (no rule covers the change): the LS on the atoms both sides have at the same
      places, undetermined, with a warning (`_fallback_slot`, P95).
    A change with only a `ts` slot keeps it. Each rule gives the same slot for the
    reverse reaction, so a TS has one graph whichever way it was built (P81).

    At a 3-centre swap (the incoming or the leaving atom closes a 3-ring with the
    centre and a neighbour it keeps, in the TS graph: a 1,2-shift, a dyotropic swap, a
    3-ring closure or opening), the backside and frontside slots are labels for
    "inverted" and "retained", with no geometric form (P101).
    """
    r, p = change.reactant, change.product
    if r is None and p is None:
        return [change.ts]
    if r == p:
        return [r]
    if r is None or p is None:
        return [_one_side_slot(r, p, gra)]
    slots: list[Stereo | None] | None = None
    no_bond_change = not (gra.breaking or gra.forming)
    if isinstance(r, Tetrahedral) and isinstance(p, Tetrahedral):
        slots = (
            [None] if no_bond_change and None in r.atoms else _centre_slot(r, p, gra)
        )
    elif (
        isinstance(r, PlanarBond)
        and isinstance(p, PlanarBond)
        and no_bond_change
        and not r.chain
    ):
        slots = [*isomers(AtropBond(atoms=r.atoms))]
    elif (swap := _bond_end_swap(r, p, gra)) is not None:
        leaving, attacking = swap
        shared_r, shared_p = _blanked(r, leaving), _blanked(p, attacking)
        if r.parity is None or p.parity is None:
            slots = [_undetermined(shared_r)]
        elif shared_r == shared_p:
            slots = [shared_r]
    if slots is not None:
        return slots
    msg = (
        f"No TS-slot rule for the change at {site(r)} from {r} to {p}: its ts slot is "
        "left undetermined"
    )
    warnings.warn(msg, stacklevel=2)
    return [_fallback_slot(r, p)]


def _bond_end_swap(
    r: Stereo | None, p: Stereo | None, gra: StereoReactionGraph
) -> tuple[int, int] | None:
    """The (leaving, attacking) atoms of a `PlanarBond` end that swaps one, or None.

    Both sides a `PlanarBond` (not a chain) on the same bond; one substituent lost and
    one gained, at the same end, the first's bond to it breaking and the second's
    forming (P95).
    """
    if not (isinstance(r, PlanarBond) and isinstance(p, PlanarBond)):
        return None
    if r.chain or p.chain or set(r.atoms[2:4]) != set(p.atoms[2:4]):
        return None
    lost = {a for a in r.atoms if a is not None} - set(p.atoms)
    gained = {a for a in p.atoms if a is not None} - set(r.atoms)
    if len(lost) != 1 or len(gained) != 1:
        return None
    (leaving,), (attacking,) = lost, gained
    breaking = {frozenset(b) for b in gra.breaking}
    forming = {frozenset(b) for b in gra.forming}
    for end in r.atoms[2:4]:
        if {end, leaving} in breaking and {end, attacking} in forming:
            return leaving, attacking
    return None


def _blanked[S: Stereo](ls: S, atom: int) -> S:
    """`ls` with `atom` replaced by None (same kind, parity and chain)."""
    atoms = tuple(None if a == atom else a for a in ls.atoms)
    return type(ls).model_validate({**dict(ls), "atoms": atoms})


def _fallback_slot(r: Stereo, p: Stereo) -> Stereo:
    """The undetermined slot of a change no rule covers, on the atoms both sides share.

    Each side keeps an atom only where the other side has it at the same set of places
    (`_places`); the kinds ordered by name when the two sides give different ones. So
    the slot is the same in either direction (P95, P81).
    """
    candidates = []
    for ls, other in ((r, p), (p, r)):
        places, mine = _places(other), _places(ls)
        atoms = tuple(
            a if a is not None and places.get(a) == mine[a] else None for a in ls.atoms
        )
        try:
            candidates.append(
                type(ls).model_validate({**dict(ls), "atoms": atoms, "parity": None})
            )
        except ValueError:
            continue
    if not candidates:
        return _undetermined(r)
    return min(candidates, key=lambda ls: (ls.kind, _sort_atoms(ls)))


def _sort_atoms(ls: Stereo) -> tuple[int, ...]:
    return tuple(-1 if a is None else a for a in ls.atoms)


def _places(ls: Stereo) -> dict[int, frozenset[int]]:
    """Each atom of an LS and the set of centres it is on (a 3-ring atom: both ends)."""
    places: dict[int, set[int]] = {}
    for centre, subs in _centres(ls):
        places.setdefault(centre, set()).add(centre)
        for a in subs:
            if a is not None:
                places.setdefault(a, set()).add(centre)
    return {a: frozenset(cs) for a, cs in places.items()}


def _centres(ls: Stereo) -> list[tuple[int, tuple[OInt, ...]]]:
    """Each centre of an LS with its substituents: the atom, or a bond's two ends."""
    if isinstance(ls, PlanarBond | AtropBond):
        a, b, end1, end2, c, d = ls.atoms
        assert end1 is not None  # noqa: S101 (bond ends are atoms)
        assert end2 is not None  # noqa: S101
        return [(end1, (a, b)), (end2, (c, d))]
    centre = ls.atoms[0]
    assert centre is not None  # noqa: S101 (a centre is an atom)
    return [(centre, ls.atoms[1:])]


def _one_side_slot(
    r: Stereo | None, p: Stereo | None, gra: StereoReactionGraph
) -> Stereo:
    """The slot of a change with an LS on one side only (`_ts_slot`)."""
    ls = r if p is None else p
    assert ls is not None  # noqa: S101 (the caller checks)
    other = "product" if p is None else "reactant"
    if isinstance(ls, PlanarBond | AtropBond) and _is_triple(gra, other, site(ls)):
        return _undetermined(ls)
    return ls


def _centre_slot(
    r: Tetrahedral, p: Tetrahedral, gra: StereoReactionGraph
) -> list[Stereo | None] | None:
    """The slot of a centre that swaps a neighbour (`_ts_slot`), or None if it doesn't.

    Inversion gives the backside TBP; retention the `Tetrahedral` with None where the
    leaving and attacking atoms meet, the same from either direction.
    """
    exchange = _exchange(r, p, gra)
    if exchange is None:
        return None
    leaving, attacking = exchange
    shared = _swapped(r.atoms, leaving, None)
    if r.parity is None or p.parity is None:
        return [Tetrahedral(atoms=shared)]
    moved = Tetrahedral(atoms=_swapped(r.atoms, leaving, attacking), parity=r.parity)
    if moved == p:
        return [Tetrahedral(atoms=shared, parity=r.parity)]
    return [_trigonal_bipyramid(r, leaving, attacking)]


def _with_ts_slots(gra: StereoReactionGraph) -> list[StereoReactionGraph]:
    """`gra` with every combination of `ts` slots at its TS sites (`_ts_slot`).

    A determined slot the rules allow is kept (a chosen twist stays one channel).
    """
    sites = set(_ts_sites(gra))
    options: list[list[StereoChange]] = []
    for c in gra.stereo_changes:
        if _site(c) not in sites:
            continue
        slots = _ts_slot(c, gra)
        if c.ts is not None and c.ts.parity is not None and c.ts in slots:
            slots = [c.ts]
        options.append(
            [
                StereoChange(reactant=c.reactant, product=c.product, ts=ts)
                for ts in slots
            ]
        )
    return [with_stereo(gra, *combo) for combo in itertools.product(*options)]


def _is_open_by_rule(change: StereoChange, gra: StereoReactionGraph) -> bool:
    """Whether the rules leave a change's `ts` slot undetermined with its sides fixed.

    A bifurcation: the configuration is set after the TS, so the TS doesn't fix the
    side slot either (P74). Also a change no rule covers, and a bond-end swap without
    retention (P95).
    """
    sides = [ls for ls in (change.reactant, change.product) if ls is not None]
    if not sides or any(ls.parity is None for ls in sides):
        return False
    if _site(change) not in _ts_sites(gra):
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slots = _ts_slot(change, gra)
    return len(slots) == 1 and slots[0] is not None and slots[0].parity is None


def _with_ts_slot(gra: StereoReactionGraph) -> StereoReactionGraph:
    """`gra` with one `ts` slot at each TS site, for a builder that returns one graph.

    A slot keeps its LS if the rules allow it; with several configurations (the two
    twisted TSs of a rotation) the slot is their LS undetermined, an unchosen element.
    """
    sites = set(_ts_sites(gra))
    changes: list[StereoChange] = []
    for c in gra.stereo_changes:
        if _site(c) not in sites:
            continue
        options = _ts_slot(c, gra)
        if c.ts in options:
            ts = c.ts
        elif len(options) == 1:
            ts = options[0]
        else:
            first = options[0]
            assert first is not None  # noqa: S101 (several options are LS)
            ts = _undetermined(first)
        changes.append(StereoChange(reactant=c.reactant, product=c.product, ts=ts))
    return with_stereo(gra, *changes)


def _exchange(
    r: Tetrahedral, p: Tetrahedral, gra: StereoReactionGraph
) -> tuple[OInt, OInt] | None:
    """The (leaving, attacking) neighbours of a centre that swaps one, or None.

    Either may be a lone pair (None); an atom's bond to the centre must break (the
    leaving one) or form (the attacking one).
    """
    center = r.atoms[0]
    lost = set(r.atoms[1:]) - set(p.atoms[1:])
    gained = set(p.atoms[1:]) - set(r.atoms[1:])
    if len(lost) != 1 or len(gained) != 1:
        return None
    (leaving,), (attacking,) = lost, gained
    breaking = {frozenset(b) for b in gra.breaking}
    forming = {frozenset(b) for b in gra.forming}
    if (leaving is None or {center, leaving} in breaking) and (
        attacking is None or {center, attacking} in forming
    ):
        return leaving, attacking
    return None


def _swapped(atoms: tuple[OInt, ...], old: OInt, new: OInt) -> tuple[OInt, ...]:
    return tuple(new if a == old else a for a in atoms)


# A regular tetrahedron's corners, with stereomolgraph's `handedness` 1
_CORNERS = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]])


def _trigonal_bipyramid(
    tet: Tetrahedral, leaving: OInt, attacking: OInt
) -> TrigonalBipyramidal:
    """The backside TS of a `Tetrahedral`: leaving and attacking atoms axial.

    The three other neighbours flatten into the equator and keep their turn as seen
    from the leaving atom, which stays on its side; the attacking atom comes from the
    other. The parity is read on ideal coordinates as stereomolgraph's
    `_trigonal_bipyramidal_from_coords` reads it, so a TS geometry gives the same LS.
    """
    center, *nbrs = tet.atoms
    xyz = _ideal_tetrahedron(tet.parity)
    k = nbrs.index(leaving)  # None: the lone pair
    axis = xyz[k]
    others = [i for i in range(4) if i != k]
    equator = np.array(
        [xyz[i] - (xyz[i] @ axis) / (axis @ axis) * axis for i in others]
    )
    parity = -int(handedness(np.array([*equator, axis])))
    return TrigonalBipyramidal(
        atoms=(center, leaving, attacking, *(nbrs[i] for i in others)),
        parity=1 if parity > 0 else -1,
    )


def _ideal_tetrahedron(parity: int | None) -> np.ndarray:
    """Four corners for n1…n4 whose `handedness` is the parity (1 if None)."""
    fourth = np.array([[-1.0, -1.0, 1.0]])
    xyz = np.concatenate([_CORNERS, fourth])
    if int(handedness(xyz)) != (parity or 1):
        xyz = xyz[[0, 1, 3, 2]]
    return xyz


def _is_triple(gra: StereoReactionGraph, side: str, bond: _Site) -> bool:
    """Whether a Lewis structure of one side has a triple bond between the two atoms."""
    if isinstance(bond, int):
        return False
    dropped = set(gra.forming if side == "reactant" else gra.breaking)
    i, j = bond
    if (i, j) in dropped or (i, j) not in set(gra.bonds):
        return False
    bonds = tuple(b for b in gra.bonds if b not in dropped)
    fragments = gra.reactant_fragments if side == "reactant" else gra.product_fragments
    return (i, j) in _triple_bonds(gra.symbols, bonds, fragments)


@functools.lru_cache(maxsize=64)
def _triple_bonds(
    symbols: tuple[str, ...],
    bonds: tuple[tuple[int, int], ...],
    fragments: tuple[Fragment, ...],
) -> frozenset[tuple[int, int]]:
    """The triple bonds of a Lewis structure of a species, by its constitution.

    Cached: the structure depends on the constitution alone, and `low_t`'s P94 test
    asks for a side's structure once per configuration of the other sites.
    """
    mol = _lewis_from_fields(symbols, bonds, fragments)
    return frozenset(
        (i, j)
        for i, j in bonds
        if mol.GetBondBetweenAtoms(i, j).GetBondTypeAsDouble() == 3  # noqa: PLR2004
    )


def _undetermined[S: Stereo](ls: S) -> S:
    """The LS with its parity unset (same kind, atoms and chain)."""
    return type(ls).model_validate({**dict(ls), "parity": None})
