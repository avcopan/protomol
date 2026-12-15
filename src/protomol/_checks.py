"""Graph-geometry checks for an assigned graph: stereo, connectivity, saddle point.

Atom i of the graph is atom i of the geometry. Each check reports where the two
disagree as data, so a caller decides what to do with it (autostorage ADR 0001).
`with_measured_parities` re-reads the parities at the graph's own sites, and
`connectivity_changes` compares a species graph's bonds with perception, and
`saddle_point_mismatches` checks a reaction graph's breaking and forming bonds against a
saddle point (prior art: automol's `geometry_matches` and `could_be_forming_bond`).
"""

from dataclasses import dataclass
from typing import overload

import numpy as np
from autogeom import Geometry

from ._geometry import _REACTING_RANGE, _check_symbols, _perceived_bonds, _read
from ._stereo import site
from ._types import (
    _LS,
    AnyGraph,
    MolGraph,
    ReactionGraph,
    StereoMolGraph,
    StereoReactionGraph,
    _site_key,
    with_stereo,
)

type _Site = int | tuple[int, int]
type _Bond = tuple[int, int]

# `autogeom.adjacency_matrix`'s default: bonded below this times the radius sum
_BOND_CUTOFF = 1.3


@overload
def with_measured_parities(
    gra: MolGraph, geo: Geometry
) -> tuple[MolGraph, tuple[_Site, ...]]: ...
@overload
def with_measured_parities(
    gra: StereoMolGraph, geo: Geometry
) -> tuple[StereoMolGraph, tuple[_Site, ...]]: ...
@overload
def with_measured_parities(
    gra: ReactionGraph, geo: Geometry
) -> tuple[ReactionGraph, tuple[_Site, ...]]: ...
@overload
def with_measured_parities(
    gra: StereoReactionGraph, geo: Geometry
) -> tuple[StereoReactionGraph, tuple[_Site, ...]]: ...
def with_measured_parities(
    gra: AnyGraph, geo: Geometry
) -> tuple[AnyGraph, tuple[_Site, ...]]:
    """`gra` with each parity the geometry contradicts flipped, and the sites flipped.

    Only the graph's own determined parities are read, with `from_geometry`'s readers:
    no site is added or removed, an undetermined parity stays undetermined
    (`with_parities` fills those), and a parity the coordinates don't decide (a flat
    centre, a double bond twisted by about 90°) is kept. On a reaction graph, the LS
    that don't change are read at the saddle point and the stereo changes are kept as
    they are, since a geometry can't decide a reacting slot. A plain graph comes back
    as it is. The sites that changed are in site order, as `geometry_mismatches` gives
    them.

    >>> from protomol import embed, examples, from_smiles
    >>> gra = examples.species()
    >>> epimer = embed(from_smiles(r"C[C@H](O)/C=C/C"))
    >>> corrected, changed = with_measured_parities(gra, epimer)
    >>> changed
    (1,)
    >>> corrected == from_smiles(r"C[C@H](O)/C=C/C")
    True

    Raises:
        GraphError: If the geometry's symbols differ from the graph's.
    """
    _check_symbols(gra, geo)
    if isinstance(gra, MolGraph | ReactionGraph):
        return gra, ()
    xyz = np.asarray(geo.coordinates, dtype=np.float64)
    read: list[_LS] = []
    for ls in (*gra.atom_stereo, *gra.bond_stereo):
        if ls.parity is None:
            continue
        got = _read(ls, xyz)
        if got.parity is not None and got != ls:
            read.append(got)
    read.sort(key=lambda ls: _site_key(site(ls)))
    changed = tuple(site(ls) for ls in read)
    if not read:
        return gra, ()
    if isinstance(gra, StereoMolGraph):
        return with_stereo(gra, *read), changed
    return with_stereo(gra, *read), changed


@dataclass(frozen=True)
class ConnectivityChanges:
    """Where a species graph and its geometry disagree on bonds.

    Returned by `connectivity_changes`.

    Each field is a sorted tuple. It is true when any field is non-empty, like a
    container, so `not connectivity_changes(gra, geo)` means they agree.

    Attributes:
        missing_bonds: The graph's bonds that are clearly broken in the geometry.
        extra_bonds: The geometry's bonds that the graph clearly doesn't have.
        borderline_bonds: The bonds the two disagree on that are near the cutoff,
            missing or extra: the cases a better cutoff could decide either way.
        fragments: The geometry's fragments, as sorted atom tuples ordered by their
            lowest atom, if it has more than the graph; else empty.
    """

    missing_bonds: tuple[_Bond, ...]
    extra_bonds: tuple[_Bond, ...]
    borderline_bonds: tuple[_Bond, ...]
    fragments: tuple[tuple[int, ...], ...]

    def __bool__(self) -> bool:
        """True if the graph and the geometry disagree anywhere."""
        return bool(
            self.missing_bonds
            or self.extra_bonds
            or self.borderline_bonds
            or self.fragments
        )


def connectivity_changes(
    gra: MolGraph | StereoMolGraph, geo: Geometry, *, margin: float = 0.1
) -> ConnectivityChanges:
    """The bonds a species graph and its geometry disagree on, atom i on atom i.

    The geometry's bonds are perceived as `from_geometry` perceives them: below 1.3
    times the covalent-radius sum, with valences capped. A disagreement is clear when
    the distance is beyond the cutoff by more than `margin` (in units of the radius
    sum): a missing bond longer than 1.3 + `margin` times the sum (a C-C bond stretched
    to 2.5 A is 1.67 times it), an extra bond shorter than 1.3 - `margin` times it.
    The rest are borderline, as is a bond the valence cap drops. When the geometry
    splits into more fragments than the graph has, its fragments are reported, so a
    caller can tell whether a perceived graph could be given their charges and spins.

    >>> from protomol import embed, examples
    >>> gra = examples.species()
    >>> connectivity_changes(gra, embed(gra))  # doctest: +NORMALIZE_WHITESPACE
    ConnectivityChanges(missing_bonds=(), extra_bonds=(), borderline_bonds=(),
                        fragments=())

    Raises:
        TypeError: For a reaction graph (see `saddle_point_mismatches`).
        GraphError: If the geometry's symbols differ from the graph's.
    """
    if not isinstance(gra, MolGraph | StereoMolGraph):
        msg = (
            "connectivity_changes takes a species graph (MolGraph or StereoMolGraph),"
            f" not {type(gra).__name__}"
        )
        raise TypeError(msg)
    _check_symbols(gra, geo)
    have = set(gra.bonds)
    found = set(_perceived_bonds(geo))
    xyz = np.asarray(geo.coordinates, dtype=np.float64)
    radii = np.asarray(geo.covalent_radii, dtype=np.float64)

    def ratio(bond: _Bond) -> float:
        i, j = bond
        return float(np.linalg.norm(xyz[i] - xyz[j]) / (radii[i] + radii[j]))

    missing = sorted(have - found)
    extra = sorted(found - have)
    clear_missing = [b for b in missing if ratio(b) > _BOND_CUTOFF + margin]
    clear_extra = [b for b in extra if ratio(b) < _BOND_CUTOFF - margin]
    borderline = sorted({*missing, *extra} - {*clear_missing, *clear_extra})
    natoms = len(gra.symbols)
    split = _fragments(natoms, found)
    return ConnectivityChanges(
        missing_bonds=tuple(clear_missing),
        extra_bonds=tuple(clear_extra),
        borderline_bonds=tuple(borderline),
        fragments=split if len(split) > len(_fragments(natoms, have)) else (),
    )


def _fragments(natoms: int, bonds: set[_Bond]) -> tuple[tuple[int, ...], ...]:
    """The connected atom groups, each sorted, ordered by their lowest atom."""
    root = list(range(natoms))

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for i, j in bonds:
        root[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(natoms):
        groups.setdefault(find(i), []).append(i)
    return tuple(sorted(tuple(g) for g in groups.values()))


@dataclass(frozen=True)
class SaddlePointMismatches:
    """Where a reaction graph and a saddle point disagree (`saddle_point_mismatches`).

    Each field is a sorted tuple. It is true when any field is non-empty, like a
    container, so `not saddle_point_mismatches(gra, geo)` means the check passed.

    Attributes:
        distant_forming_bonds: Forming bonds whose atoms aren't each among the other's
            nearest non-bonded atoms: the incoming atom isn't where the graph says.
        unstretched_breaking_bonds: Breaking bonds no longer than a full bond.
        severed_breaking_bonds: Breaking bonds already broken.
    """

    distant_forming_bonds: tuple[_Bond, ...]
    unstretched_breaking_bonds: tuple[_Bond, ...]
    severed_breaking_bonds: tuple[_Bond, ...]

    def __bool__(self) -> bool:
        """True if the graph and the saddle point disagree anywhere."""
        return bool(
            self.distant_forming_bonds
            or self.unstretched_breaking_bonds
            or self.severed_breaking_bonds
        )


def saddle_point_mismatches(
    gra: ReactionGraph | StereoReactionGraph,
    geo: Geometry,
    *,
    nearest_margin: float = 0.2,
    reacting_range: tuple[float, float] = _REACTING_RANGE,
) -> SaddlePointMismatches:
    """Where a saddle point's geometry and its reaction graph's bond changes disagree.

    Distances are compared as ratios to the covalent-radius sum, atom i on atom i.

    - Each forming bond's atoms must each be among the other's nearest non-bonded
      atoms: no other atom more than 2 bonds away on the reactant side may be closer
      than the partner's ratio divided by 1 + `nearest_margin`.
    - Each breaking bond must be stretched but not severed: its ratio within
      `reacting_range`, by default the range `geometry_mismatches` uses (a full bond is
      up to about 1.03 times the sum).

    Only the bond changes are checked: compare the other bonds and the stereo with
    `geometry_mismatches`.

    >>> from protomol import embed, examples, reactants
    >>> ts = examples.abstraction_ts()  # C0-H3 breaks, O2-H3 forms
    >>> geo = embed(reactants(ts))  # a minimum: H3 still on C0, the O anywhere
    >>> saddle_point_mismatches(ts, geo).unstretched_breaking_bonds
    ((0, 3),)

    Raises:
        TypeError: For a species graph (see `connectivity_changes`).
        GraphError: If the geometry's symbols differ from the graph's.
    """
    if not isinstance(gra, ReactionGraph | StereoReactionGraph):
        msg = (
            "saddle_point_mismatches takes a reaction graph (ReactionGraph or"
            f" StereoReactionGraph), not {type(gra).__name__}"
        )
        raise TypeError(msg)
    _check_symbols(gra, geo)
    xyz = np.asarray(geo.coordinates, dtype=np.float64)
    radii = np.asarray(geo.covalent_radii, dtype=np.float64)
    dists = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    ratios = dists / (radii[:, None] + radii[None, :])
    nbrs: dict[int, set[int]] = {i: set() for i in range(len(gra.symbols))}
    for i, j in set(gra.bonds) - set(gra.forming):
        nbrs[i].add(j)
        nbrs[j].add(i)

    def among_nearest(i: int, j: int) -> bool:
        near = {i} | nbrs[i] | {n2 for n1 in nbrs[i] for n2 in nbrs[n1]}
        others = [k for k in range(len(gra.symbols)) if k not in near]
        closest = min((ratios[i, k] for k in others), default=np.inf)
        return ratios[i, j] <= (1 + nearest_margin) * closest

    lo, hi = reacting_range
    return SaddlePointMismatches(
        distant_forming_bonds=tuple(
            (i, j)
            for i, j in sorted(gra.forming)
            if not (among_nearest(i, j) and among_nearest(j, i))
        ),
        unstretched_breaking_bonds=tuple(
            b for b in sorted(gra.breaking) if ratios[b] < lo
        ),
        severed_breaking_bonds=tuple(b for b in sorted(gra.breaking) if ratios[b] > hi),
    )
