"""Graphs and geometries: `from_geometry`, `embed`, `with_parities`, the mismatch check.

Atom i of the graph is atom i of the geometry. `from_geometry` takes the LS sites
`from_smiles` gives (the low-T approximation, through the same pipeline) and reads each
site's parity from the coordinates. `embed` runs RDKit's ETKDG on the graph's Lewis
structure, with its determined LS as constraints, and checks the result with the same
parity readers. `geometry_mismatches` compares a graph with a geometry through the same
bond perception and parity readers (P61). `with_parities` fills a graph's undetermined
parities from a geometry, a species' or a saddle point's (P96, P97).
"""

import itertools
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, overload

import numpy as np
from autogeom import Geometry, adjacency_matrix
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from ._lewis import _lewis
from ._model import GraphError
from ._smiles import _from_rdkit_mol
from ._stereo import (
    AtropBond,
    PlanarBond,
    Stereo,
    StereoChange,
    Tetrahedral,
    TrigonalBipyramidal,
    site,
)
from ._ts import _ts_sites, _ts_slot, _undetermined
from ._types import (
    AnyGraph,
    AtomPair,
    Fragment,
    MolGraph,
    ReactionGraph,
    StereoMolGraph,
    StereoReactionGraph,
    _site,
    _site_key,
    with_stereo,
)
from ._vendor.stereomolgraph.coords import handedness

type _Coords = np.ndarray[tuple[int, int], np.dtype[np.float64]]  # (n, 3)
type _PairMatrix = np.ndarray[tuple[int, int], np.dtype[np.float64]]  # (n, n)
type _Vector = np.ndarray[tuple[int], np.dtype[np.float64]]

# Below these, a centre is flat or a bond twisted by about 90° (no parity is read)
_MIN_VOLUME = 0.3  # |det| of three unit-vector differences; ideal tetrahedron: 3.08
_MIN_COSINE = 0.3  # |cos| (planar) or |sin| (axial) of the dihedral between the ends
# A breaking or forming bond's length at a TS, over the covalent-radius sum (P69)
# (a full bond is up to about 1.03 times the sum with autogeom's radii)
_REACTING_RANGE = (1.05, 2.0)
# Bonded below this times the covalent-radius sum (`autogeom.adjacency_matrix`'s sigma)
_BOND_CUTOFF = 1.3

_EMBED_ATTEMPTS = 100  # ETKDG random seeds 0, 1, …
_PYRAMID_HEIGHT = 0.35  # Å of a pyramidal centre above its neighbours' plane
_FRAGMENT_GAP = 3.0  # Å between the fragments of a disconnected graph, along x
_FLIP_TAG = {
    Chem.ChiralType.CHI_TETRAHEDRAL_CW: Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW: Chem.ChiralType.CHI_TETRAHEDRAL_CW,
}


def from_geometry(
    geo: Geometry, *, fragments: Sequence[Fragment] | None = None
) -> StereoMolGraph:
    """The stereo graph of a geometry, keeping its atom order.

    Bonds come from covalent radii (`autogeom.adjacency_matrix`, with valences capped),
    and a Lewis structure from autogeom's solver, one fragment at a time with its own
    charge and spin. The LS sites are the ones `from_smiles` would give for that
    structure (the low-T approximation), and every site's parity is read from the
    coordinates, trivial sites included, so the graph describes this geometry atom for
    atom. A site whose coordinates don't decide it (a flat centre, a double bond
    twisted by about 90°) stays undetermined.

    A geometry has only the totals. Without `fragments`, each perceived piece is read
    as a connected graph would be (ADR 0001): neutral, with the spins its unused
    valence allows, and the fragments are filled in when exactly one assignment fits
    the geometry's spin. A CH3···O2 complex with spin 3 is CH3 1 and O2 2; with spin 1,
    O2 could be 0 or 2, so it needs `fragments`.

    >>> import autogeom
    >>> geo = autogeom.Geometry(
    ...     symbols=["O", "H", "H"],
    ...     coordinates=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    ...     charge=0,
    ...     spin=0,
    ... )
    >>> from_geometry(geo).bonds
    ((0, 1), (0, 2))

    Args:
        geo: The geometry, with its total charge and spin.
        fragments: One `Fragment` per perceived connected piece, checked against the
            pieces and the geometry's totals.

    Raises:
        GraphError: If `fragments` isn't given and the geometry's charge or spin
            doesn't fix its pieces' (a charge on several pieces, a spin that several
            assignments fit), if `fragments` aren't its connected pieces or don't
            give its charge and spin, or if no Lewis structure fits a fragment.
    """
    data: dict[str, Any] = {
        "symbols": geo.symbols,
        "bonds": _perceived_bonds(geo),
        "charge": geo.charge,
        "spin": geo.spin,
    }
    if fragments is not None:
        data["fragments"] = fragments
    checked = MolGraph(**data)
    gra = _from_rdkit_mol(
        _lewis(checked),
        charge=geo.charge,
        spin=geo.spin,
        fragments=checked.fragments,
    )
    return _with_parities_from(gra, np.asarray(geo.coordinates, dtype=np.float64))


@dataclass(frozen=True)
class GeometryMismatches:
    """Where a graph and a geometry disagree (`geometry_mismatches`).

    Each field is a sorted tuple. It is true when any field is non-empty, like a
    container, so `not geometry_mismatches(gra, geo)` means they agree (P77).

    Attributes:
        missing_bonds: The graph's bonds that the geometry doesn't have.
        extra_bonds: The geometry's bonds that the graph doesn't have.
        reacting_bonds: A reaction graph's breaking and forming bonds whose length in
            the geometry is outside a TS's range: a full bond (at most 1.05 times the
            covalent-radius sum), or longer than twice the sum (P69). Empty for a
            species.
        stereo: The sites (as `site(ls)` gives them) of the LS whose parity the
            geometry contradicts.
    """

    missing_bonds: tuple[tuple[int, int], ...]
    extra_bonds: tuple[tuple[int, int], ...]
    reacting_bonds: tuple[tuple[int, int], ...]
    stereo: tuple[int | AtomPair, ...]

    def __bool__(self) -> bool:
        """True if the graph and the geometry disagree anywhere."""
        return bool(
            self.missing_bonds or self.extra_bonds or self.reacting_bonds or self.stereo
        )


def geometry_mismatches(gra: AnyGraph, /, geo: Geometry) -> GeometryMismatches:
    """Where the graph and the geometry disagree, atom i on atom i.

    Bonds are perceived from covalent radii as `from_geometry` perceives them, and each
    determined LS's parity is read with `from_geometry`'s readers. An LS the
    coordinates don't decide (a flat centre, a double bond twisted by about 90°) is
    not a mismatch, and neither is an undetermined LS.

    A reaction graph's geometry is its TS's: the bonds that neither break nor form
    are compared, the breaking and forming bonds must be partial (`reacting_bonds`),
    and the LS that don't change and the determined `ts` slots are read, a slot on its
    listed neighbours (P69). An end point is checked on its side:
    `geometry_mismatches(products(ts), geo)`.

    >>> from protomol import embed, examples, from_smiles
    >>> gra = examples.species()
    >>> geometry_mismatches(gra, embed(gra))
    GeometryMismatches(missing_bonds=(), extra_bonds=(), reacting_bonds=(), stereo=())
    >>> bool(geometry_mismatches(gra, embed(gra)))
    False
    >>> geometry_mismatches(gra, embed(from_smiles(r"C[C@H](O)/C=C/C"))).stereo
    (1,)

    Raises:
        GraphError: If the geometry's symbols differ from the graph's.
        NotImplementedError: For an LS kind the readers don't read (only
            `Tetrahedral`, `TrigonalBipyramidal`, `PlanarBond` and `AtropBond` are
            read).
    """
    _check_symbols(gra, geo)
    changing: set[tuple[int, int]] = (
        {*gra.breaking, *gra.forming}
        if isinstance(gra, ReactionGraph | StereoReactionGraph)
        else set()
    )
    graph_bonds = set(gra.bonds) - changing
    geo_bonds = set(_perceived_bonds(geo)) - changing
    ratios = _radius_ratios(geo)
    reacting = [
        b
        for b in sorted(changing)
        if not _REACTING_RANGE[0] <= ratios[b] <= _REACTING_RANGE[1]
    ]
    xyz = np.asarray(geo.coordinates, dtype=np.float64)
    stereo: list[int | tuple[int, int]] = []
    if isinstance(gra, StereoMolGraph | StereoReactionGraph):
        lss: list[Stereo] = [*gra.atom_stereo, *gra.bond_stereo]
        if isinstance(gra, StereoReactionGraph):
            lss.extend(c.ts for c in gra.stereo_changes if c.ts is not None)
        for ls in sorted(lss, key=lambda ls: _site_key(site(ls))):
            if ls.parity is None:
                continue
            measured = _ls_from_coords(ls, xyz)
            if measured.parity is not None and measured != ls:
                stereo.append(site(ls))
    return GeometryMismatches(
        missing_bonds=tuple(sorted(graph_bonds - geo_bonds)),
        extra_bonds=tuple(sorted(geo_bonds - graph_bonds)),
        reacting_bonds=tuple(reacting),
        stereo=tuple(stereo),
    )


def _check_symbols(gra: AnyGraph, geo: Geometry) -> None:
    """Raise a `GraphError` unless the geometry has the graph's atoms, in order."""
    if tuple(geo.symbols) != gra.symbols:
        msg = f"The geometry's atoms {geo.symbols} differ from the graph's"
        raise GraphError(msg)


def embed(gra: MolGraph | StereoMolGraph, /) -> Geometry:
    """A 3D geometry of the graph, in its atom order, with its charge and spin.

    RDKit's ETKDG embeds a Lewis structure of the graph (`_lewis`), with each determined
    `Tetrahedral` (lone-pair centres included) as a chiral tag and each determined
    `PlanarBond` on a double bond as cis/trans bond stereo. Every determined LS is then
    read back from the coordinates, so `from_geometry(embed(gra))` has the same LS. An
    LS ETKDG can't hold (a radical's planar bond, a chain LS) is met by embedding again
    with the next random seed. Undetermined LS take whatever configuration comes out.
    The seeds are fixed, so the result is reproducible. The fragments of a disconnected
    graph are set 3 Å apart.

    >>> from protomol import examples, from_geometry
    >>> gra = examples.species()
    >>> geo = embed(gra)
    >>> geo.symbols == list(gra.symbols), geo.coordinates.shape
    (True, (16, 3))
    >>> from_geometry(geo) == gra
    True

    Raises:
        TypeError: For a reaction graph.
        GraphError: If no Lewis structure fits the graph, or no embedding meets its LS.
    """
    if not isinstance(gra, MolGraph | StereoMolGraph):
        msg = f"embed takes a MolGraph or a StereoMolGraph, not {type(gra).__name__}"
        raise TypeError(msg)
    lss = (
        [ls for ls in (*gra.atom_stereo, *gra.bond_stereo) if ls.parity is not None]
        if isinstance(gra, StereoMolGraph)
        else []
    )
    mol = Chem.RWMol(_lewis(gra))
    tags = _set_stereo_tags(mol, lss)
    for seed in range(_EMBED_ATTEMPTS):
        params = rdDistGeom.ETKDGv3()
        params.randomSeed = seed
        if rdDistGeom.EmbedMolecule(mol, params) != 0:
            continue
        xyz = _pyramidalized(mol.GetConformer().GetPositions(), lss)
        wrong = [ls for ls in lss if _ls_from_coords(ls, xyz) != ls]
        if not wrong:
            coords = _spread_fragments(mol, xyz)
            return Geometry(
                symbols=list(gra.symbols),
                coordinates=coords,
                charge=gra.charge,
                spin=gra.spin,
            )
        # A tag whose centre came out inverted: RDKit's sense is the other one
        for ls in wrong:
            center = ls.atoms[0]
            if isinstance(ls, Tetrahedral) and center in tags:
                tags[center] = _FLIP_TAG[tags[center]]
                mol.GetAtomWithIdx(center).SetChiralTag(tags[center])
    msg = f"No embedding in {_EMBED_ATTEMPTS} attempts meets the LS of {gra}"
    raise GraphError(msg)


def _perceived_bonds(geo: Geometry) -> list[tuple[int, int]]:
    """The geometry's bonds from covalent radii (valences capped), as sorted pairs."""
    amat = adjacency_matrix(geo, sigma=_BOND_CUTOFF, enforce_valence=True)
    return [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(amat)), strict=True)]


def _radius_ratios(geo: Geometry) -> _PairMatrix:
    """Each pair's distance over its covalent-radius sum, as an (n, n) matrix."""
    xyz = np.asarray(geo.coordinates, dtype=np.float64)
    radii = np.asarray(geo.covalent_radii, dtype=np.float64)
    dists = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    return dists / (radii[:, None] + radii[None, :])


def _set_stereo_tags(mol: Chem.RWMol, lss: list[Stereo]) -> dict[int, Chem.ChiralType]:
    """Tag `mol` for ETKDG: chiral tags on the centres, cis/trans on double bonds.

    A chiral tag's sense depends on RDKit's neighbour order, so every centre starts
    clockwise and `embed` flips the ones that come out inverted. Returns the tags.
    """
    tags = {}
    for ls in lss:
        if isinstance(ls, Tetrahedral):
            tags[ls.atoms[0]] = Chem.ChiralType.CHI_TETRAHEDRAL_CW
            mol.GetAtomWithIdx(ls.atoms[0]).SetChiralTag(tags[ls.atoms[0]])
        elif isinstance(ls, PlanarBond) and not ls.chain:
            a, b, end1, end2, c, d = ls.atoms
            bond = mol.GetBondBetweenAtoms(end1, end2)
            if bond is None or bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            # a is cis to c; with b or d in their place, the sense flips
            x, x_flipped = (a, False) if a is not None else (b, True)
            y, y_flipped = (c, False) if c is not None else (d, True)
            if x is None or y is None:
                continue
            if bond.GetBeginAtomIdx() != end1:
                x, y = y, x
            bond.SetStereoAtoms(x, y)
            bond.SetStereo(
                Chem.BondStereo.STEREOCIS
                if x_flipped == y_flipped
                else Chem.BondStereo.STEREOTRANS
            )
    return tags


def _pyramidalized(xyz: _Coords, lss: list[Stereo]) -> _Coords:
    """`xyz` with each flat centre of a determined three-neighbour LS made pyramidal.

    ETKDG keeps an atom flat if RDKit calls it sp2, whatever its chiral tag: the N of an
    N-acyl aziridine, or a radical centre. Each `Tetrahedral` with a `None` slot (a lone
    pair or an unpaired electron) whose centre the coordinates leave undetermined is
    moved `_PYRAMID_HEIGHT` out of its neighbours' plane, to the side of its parity.
    """
    xyz = np.array(xyz, dtype=np.float64)
    for ls in lss:
        if (
            not isinstance(ls, Tetrahedral)
            or None not in ls.atoms
            or _tetrahedral_from_coords(ls, xyz).parity is not None
        ):
            continue
        center = ls.atoms[0]
        nbrs = [n for n in ls.atoms[1:] if n is not None]
        normal = _unit(
            np.cross(xyz[nbrs[1]] - xyz[nbrs[0]], xyz[nbrs[2]] - xyz[nbrs[0]])
        )
        foot = xyz[center] - np.dot(xyz[center] - xyz[nbrs[0]], normal) * normal
        for sign in (1, -1):
            xyz[center] = foot + sign * _PYRAMID_HEIGHT * normal
            if _tetrahedral_from_coords(ls, xyz) == ls:
                break
    return xyz


def _spread_fragments(mol: Chem.Mol, xyz: _Coords) -> _Coords:
    """Each fragment centred, then set along x with `_FRAGMENT_GAP` between them."""
    coords = np.array(xyz, dtype=np.float64)
    start = 0.0
    for frag in Chem.GetMolFrags(mol):
        idx = list(frag)
        part = coords[idx] - coords[idx].mean(axis=0)
        part[:, 0] += start - part[:, 0].min()
        coords[idx] = part
        start = part[:, 0].max() + _FRAGMENT_GAP
    return coords


@overload
def with_parities(gra: StereoMolGraph, /, geo: Geometry) -> StereoMolGraph: ...
@overload
def with_parities(
    gra: StereoReactionGraph, /, geo: Geometry
) -> StereoReactionGraph: ...
def with_parities(
    gra: StereoMolGraph | StereoReactionGraph, /, geo: Geometry
) -> StereoMolGraph | StereoReactionGraph:
    """`gra` with each undetermined parity the coordinates decide, atom i on atom i.

    A determined parity is never changed and no site is added or removed; a parity the
    coordinates don't decide (a flat centre, a bond twisted by about 90°) stays
    undetermined. It uses `from_geometry`'s readers and thresholds. On a species this
    is how a scheme's added sites get their parities (P57): `with_parities(low_t(gra),
    geo)`.

    On a reaction graph, `geo` is the saddle point's (P97). Each undetermined unchanged
    LS and each undetermined side slot of a change is read from `geo` on its own atoms
    (the partial bonds have positions at the TS). Each `ts` slot at a TS site then
    follows from the sides by the TS-slot rules; where they give several (a rotation's
    two twisted TSs), it is the one `geo` reads, else undetermined. A channel with no
    bond change (a rotation or an inversion) keeps its TS sites' side slots open, since
    the TS is between them. No other `ts` slot is read, so a 3-centre swap's label is
    never read (P101). A lone-pair centre in the reacting core keeps the parity read at
    the TS, even where the minimum the TS leads to has the other invertomer (P100).

    >>> from protomol import from_smiles, low_t, without_stereo
    >>> smg = from_smiles("C[C@@H](O)F")
    >>> geo = embed(smg)
    >>> with_parities(low_t(without_stereo(smg)), geo) == smg
    True

    Raises:
        GraphError: If the geometry's symbols differ from the graph's.
    """
    _check_symbols(gra, geo)
    xyz = np.asarray(geo.coordinates, dtype=np.float64)
    if isinstance(gra, StereoReactionGraph):
        return _with_reaction_parities(gra, xyz)
    lss = [
        _read(ls, xyz)
        for ls in (*gra.atom_stereo, *gra.bond_stereo)
        if ls.parity is None
    ]
    return with_stereo(gra, *lss)


def _with_reaction_parities(
    gra: StereoReactionGraph, xyz: _Coords
) -> StereoReactionGraph:
    """P97: side slots and unchanged LS read at the TS, `ts` slots by the rules."""
    no_bond_change = not (gra.breaking or gra.forming)
    sites = set(_ts_sites(gra))
    items: list[Stereo | StereoChange] = [
        _read(ls, xyz)
        for ls in (*gra.atom_stereo, *gra.bond_stereo)
        if ls.parity is None
    ]
    for c in gra.stereo_changes:
        at_ts = _site(c) in sites
        if no_bond_change and at_ts:
            r, p = c.reactant, c.product
        else:
            r, p = _read_slot(c.reactant, xyz), _read_slot(c.product, xyz)
        ts = c.ts
        if at_ts and ts is not None and ts.parity is None:
            ts = _ts_from_sides(StereoChange(reactant=r, product=p, ts=ts), gra, xyz)
        new = StereoChange(reactant=r, product=p, ts=ts)
        if new != c:
            items.append(new)
    return with_stereo(gra, *items) if items else gra


def _ts_from_sides(
    change: StereoChange, gra: StereoReactionGraph, xyz: _Coords
) -> Stereo | None:
    """The `ts` slot the rules give for the sides; of several, the one `xyz` reads."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a change no rule covers: `low_t` warned
        options = _ts_slot(change, gra)
    if len(options) == 1:
        return options[0]
    first = options[0]
    assert first is not None  # noqa: S101 (several options are LS)
    got = _read(_undetermined(first), xyz)
    return got if got.parity is not None and got in options else _undetermined(first)


def _read_slot(ls: Stereo | None, xyz: _Coords) -> Stereo | None:
    """A side slot read from the coordinates if it is undetermined."""
    return ls if ls is None or ls.parity is not None else _read(ls, xyz)


def _read[S: Stereo](ls: S, xyz: _Coords) -> S:
    """`ls` read from the coordinates, or as it is for a kind no reader covers."""
    try:
        got = _ls_from_coords(ls, xyz)
    except NotImplementedError:
        return ls
    assert isinstance(got, type(ls))  # noqa: S101 (a reader keeps the kind)
    return got


def _with_parities_from(gra: StereoMolGraph, xyz: _Coords) -> StereoMolGraph:
    """`gra` with each LS's parity read from the coordinates (undetermined if unclear).

    Only the kinds the low-T scheme gives: `Tetrahedral`, `PlanarBond`, `AtropBond`.
    """
    lss = [_ls_from_coords(ls, xyz) for ls in (*gra.atom_stereo, *gra.bond_stereo)]
    return with_stereo(gra, *lss)


def _ls_from_coords(ls: Stereo, xyz: _Coords) -> Stereo:
    """The configuration of `ls` in the coordinates, or `ls` undetermined if unclear."""
    if isinstance(ls, Tetrahedral):
        return _tetrahedral_from_coords(ls, xyz)
    if isinstance(ls, TrigonalBipyramidal):
        return _trigonal_bipyramidal_from_coords(ls, xyz)
    if isinstance(ls, PlanarBond):
        return _planar_bond_from_coords(ls, xyz)
    if isinstance(ls, AtropBond):
        return _atrop_bond_from_coords(ls, xyz)
    msg = f"Reading a {ls.kind} from coordinates is not implemented"
    raise NotImplementedError(msg)


def _tetrahedral_from_coords(ls: Tetrahedral, xyz: _Coords) -> Tetrahedral:
    """Stereomolgraph's `handedness` of n1…n4 as unit vectors from the centre.

    A lone pair (None) points opposite the sum of the other three.
    """
    center, *nbrs = ls.atoms
    vecs = [None if n is None else _unit(xyz[n] - xyz[center]) for n in nbrs]
    if sum(v is None for v in vecs) > 1:
        return Tetrahedral(atoms=ls.atoms)
    known = [v for v in vecs if v is not None]
    points = np.array([-np.sum(known, axis=0) if v is None else v for v in vecs])
    if abs(np.linalg.det(points[1:] - points[0])) < _MIN_VOLUME:
        return Tetrahedral(atoms=ls.atoms)
    parity = int(handedness(points))
    return Tetrahedral(atoms=ls.atoms, parity=1 if parity > 0 else -1)


def _trigonal_bipyramidal_from_coords(
    ls: TrigonalBipyramidal, xyz: _Coords
) -> TrigonalBipyramidal:
    """The axial pair has the widest angle; the parity is stereomolgraph's reading.

    As stereomolgraph's `_trigonal_bipyramidal_from_coords`: with a1 and a2 axial,
    the parity is minus the `handedness` of (e1, e2, e3, a1), which must equal that of
    (e1, e2, e3, a2). Undetermined if they differ, or with a lone pair (None).
    """
    center, *nbrs = ls.atoms
    if None in nbrs:
        return TrigonalBipyramidal(atoms=ls.atoms)
    vecs = np.array([_unit(xyz[n] - xyz[center]) for n in nbrs])
    i, j = min(
        itertools.combinations(range(5), 2),
        key=lambda pair: float(np.dot(vecs[pair[0]], vecs[pair[1]])),
    )
    equator = [k for k in range(5) if k not in (i, j)]
    top = -int(handedness(vecs[[*equator, i]]))
    bottom = int(handedness(vecs[[*equator, j]]))
    if top != bottom or top == 0:
        return TrigonalBipyramidal(atoms=ls.atoms)
    return TrigonalBipyramidal(
        atoms=(center, *(nbrs[k] for k in (i, j, *equator))),
        parity=1 if top > 0 else -1,
    )


def _planar_bond_from_coords(ls: PlanarBond, xyz: _Coords) -> PlanarBond:
    """A cis to c (the atoms as given) or trans (c and d swapped)."""
    sides = _end_sides(ls.atoms, xyz)
    if sides is None:
        return PlanarBond(atoms=ls.atoms, chain=ls.chain)
    s1, s2, _ = sides
    cosine = float(np.dot(s1, s2))
    if abs(cosine) < _MIN_COSINE:
        return PlanarBond(atoms=ls.atoms, chain=ls.chain)
    a, b, end1, end2, c, d = ls.atoms
    atoms = (a, b, end1, end2, c, d) if cosine > 0 else (a, b, end1, end2, d, c)
    return PlanarBond(atoms=atoms, parity=0, chain=ls.chain)


def _atrop_bond_from_coords(ls: AtropBond, xyz: _Coords) -> AtropBond:
    """Parity 1 when the triple product n.(s1 x s2) > 0, n pointing from end1 to end2.

    s1 points from b to a and s2 from d to c, both perpendicular to the axis. This reads
    stereomolgraph's `AtropBond` diagram with ◀ as a wedge toward the viewer: with c, d
    in the page, parity 1 has a in front.
    """
    sides = _end_sides(ls.atoms, xyz)
    if sides is None:
        return AtropBond(atoms=ls.atoms, chain=ls.chain)
    s1, s2, axis = sides
    sine = float(np.dot(axis, np.cross(s1, s2)))
    if abs(sine) < _MIN_COSINE:
        return AtropBond(atoms=ls.atoms, chain=ls.chain)
    return AtropBond(atoms=ls.atoms, parity=1 if sine > 0 else -1, chain=ls.chain)


def _end_sides(
    atoms: tuple[int | None, ...], xyz: _Coords
) -> tuple[_Vector, _Vector, _Vector] | None:
    """For a bond LS (a, b, end1, end2, c, d): (s1, s2, axis) as unit vectors.

    s1 is the direction from b to a and s2 from d to c, perpendicular to the end1 → end2
    axis; a missing substituent (None) counts as the zero vector. None if either end
    has no direction (its substituents lie on the axis).
    """
    a, b, end1, end2, c, d = atoms
    assert end1 is not None  # noqa: S101  (bond LS ends are atoms)
    assert end2 is not None  # noqa: S101
    axis = _unit(xyz[end2] - xyz[end1])

    def side(x: int | None, y: int | None, end: int) -> _Vector | None:
        vec = sum(
            (
                sign * _unit(xyz[n] - xyz[end])
                for sign, n in ((1, x), (-1, y))
                if n is not None
            ),
            start=np.zeros(3),
        )
        vec = vec - np.dot(vec, axis) * axis
        norm = np.linalg.norm(vec)
        return None if norm < 1e-3 else vec / norm  # noqa: PLR2004

    s1, s2 = side(a, b, end1), side(c, d, end2)
    if s1 is None or s2 is None:
        return None
    return s1, s2, axis


def _unit(vec: _Vector) -> _Vector:
    return vec / np.linalg.norm(vec)
