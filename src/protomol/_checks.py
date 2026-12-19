"""Graph-geometry checks for an assigned graph: one report, one correction.

Atom i of the graph is atom i of the geometry. `geometry_mismatches` reports where the
two disagree as data, so a caller decides what to do with it (autostorage ADR 0001):
the connectivity (on a saddle point, the bonds that neither break nor form, and
whether the breaking and forming bonds' atoms are near enough to interact) and the
stereo. `with_measured_parities` corrects a graph's
parities at its own sites, the only disagreement a graph can be corrected for in place.
"""

from dataclasses import astuple, dataclass

import networkx as nx
import numpy as np
from autogeom import Geometry

from ._geometry import (
    _BOND_CUTOFF,
    _check_symbols,
    _ls_from_coords,
    _perceived_bonds,
    _radius_ratios,
    _read,
)
from ._stereo import Stereo, site
from ._types import (
    AnyGraph,
    AtomPair,
    MolGraph,
    ReactionGraph,
    StereoMolGraph,
    StereoReactionGraph,
    _site_key,
    with_stereo,
)

# Beyond this times the covalent-radius sum, a breaking or forming bond's atoms don't
# interact (the old upper bound of a reacting bond at a saddle point, P69)
_REACTING_CUTOFF = 2.0


@dataclass(frozen=True)
class ConnectivityMismatches:
    """Where a graph's bonds and its geometry disagree (`GeometryMismatches`).

    Each field is a sorted tuple. It is true when any field is non-empty, like a
    container. A bond within the margin of the cutoff agrees either way, so a field
    lists only clear differences.

    Attributes:
        missing_bonds: The graph's bonds that are clearly broken in the geometry.
        extra_bonds: The geometry's bonds that the graph clearly doesn't have.
        fragments: The connected pieces of the graph with those differences made, as
            sorted atom tuples ordered by their lowest atom, if it has more than the
            graph; else empty.
        distant_reacting_bonds: A reaction graph's breaking and forming bonds whose
            atoms are too far apart to interact. Empty for a species graph.
    """

    missing_bonds: tuple[AtomPair, ...]
    extra_bonds: tuple[AtomPair, ...]
    fragments: tuple[tuple[int, ...], ...]
    distant_reacting_bonds: tuple[AtomPair, ...]

    def __bool__(self) -> bool:
        """True if the graph and the geometry disagree on any bond."""
        return any(astuple(self))


@dataclass(frozen=True)
class GeometryMismatches:
    """Where a graph and its geometry disagree (`geometry_mismatches`).

    It is true when either part is, like a container, so
    `not geometry_mismatches(gra, geo)` means they agree.

    Attributes:
        connectivity: Where the bonds disagree.
        stereo: The sites (as `site(ls)` gives them, in site order) of the determined
            LS whose parity the geometry contradicts.
    """

    connectivity: ConnectivityMismatches
    stereo: tuple[int | AtomPair, ...]

    def __bool__(self) -> bool:
        """True if the graph and the geometry disagree anywhere."""
        return bool(self.connectivity) or bool(self.stereo)


def geometry_mismatches(
    gra: AnyGraph,
    /,
    geo: Geometry,
    *,
    margin: float = 0.1,
    reacting_cutoff: float = _REACTING_CUTOFF,
) -> GeometryMismatches:
    """Where the graph and the geometry disagree, atom i on atom i.

    Distances are compared as ratios to the covalent-radius sum. Only basic
    consistency is checked: whether a saddle point is the TS of its graph can't be
    told from its structure alone.

    **Connectivity.** The geometry's bonds are perceived as `from_geometry` perceives
    them: below 1.3 times the sum, with valences capped (shortest first). A graph's
    bond is missing if its ratio is beyond 1.3 + `margin`, and a perceived bond is
    extra if within 1.3 - `margin`; a bond nearer the cutoff agrees either way. The
    pieces of the graph with those differences made are reported if there are more of
    them than the graph has.

    A reaction graph's geometry is its saddle point's. Its other bonds are compared as
    above, and the breaking and forming bonds count as bonds for the pieces (so a
    saddle point splits only where another bond is severed). A breaking or forming
    bond is reported only if its ratio is beyond `reacting_cutoff`. An end point is
    checked on its side: `geometry_mismatches(products(ts), geo)`.

    **Stereo.** Each determined LS's parity is read with `from_geometry`'s readers, and
    on a reaction graph each determined `ts` slot too, on its listed neighbours. An LS
    the coordinates don't decide (a flat centre, a double bond twisted by about 90°) is
    not a mismatch, and neither is an undetermined LS.

    >>> from protomol import embed, examples, from_smiles, reactants
    >>> gra = examples.species()
    >>> bool(geometry_mismatches(gra, embed(gra)))
    False
    >>> geometry_mismatches(gra, embed(from_smiles(r"C[C@H](O)/C=C/C"))).stereo
    (1,)
    >>> ts = examples.abstraction_ts()  # C0-H3 breaks, O2-H3 forms
    >>> geo = embed(reactants(ts))  # a minimum: the OH set 3 A away
    >>> geometry_mismatches(ts, geo).connectivity.distant_reacting_bonds
    ((2, 3),)

    Raises:
        GraphError: If the geometry's symbols differ from the graph's.
        NotImplementedError: For an LS kind the readers don't read (only
            `Tetrahedral`, `TrigonalBipyramidal`, `PlanarBond` and `AtropBond` are
            read).
    """
    _check_symbols(gra, geo)
    return GeometryMismatches(
        connectivity=_connectivity_mismatches(
            gra, geo, margin=margin, reacting_cutoff=reacting_cutoff
        ),
        stereo=_stereo_mismatches(gra, geo),
    )


def with_measured_parities[G: AnyGraph](
    gra: G, /, geo: Geometry
) -> tuple[G, tuple[int | AtomPair, ...]]:
    """`gra` with each parity the geometry contradicts flipped, and the sites flipped.

    Only the graph's determined parities are re-read: an undetermined one stays so
    (`with_parities` fills those), and one the coordinates can't decide is kept. A
    reaction graph's stereo changes are left as they are, and a plain graph comes back
    unchanged. The flipped sites are in site order.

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
        NotImplementedError: For a determined LS of a kind the readers don't read
            (only `Tetrahedral`, `TrigonalBipyramidal`, `PlanarBond` and `AtropBond`
            are read).
    """
    _check_symbols(gra, geo)
    if isinstance(gra, MolGraph | ReactionGraph):
        return gra, ()
    xyz = np.asarray(geo.coordinates, dtype=np.float64)
    corrections: list[Stereo] = []
    for ls in (*gra.atom_stereo, *gra.bond_stereo):
        if ls.parity is None:
            continue
        measured = _read(ls, xyz)
        if measured.parity is not None and measured != ls:
            corrections.append(measured)
    corrections.sort(key=lambda ls: _site_key(site(ls)))
    changed = tuple(site(ls) for ls in corrections)
    return with_stereo(gra, *corrections), changed


def _connectivity_mismatches(
    gra: AnyGraph, geo: Geometry, *, margin: float, reacting_cutoff: float
) -> ConnectivityMismatches:
    """The connectivity part of `geometry_mismatches`."""
    changing: set[AtomPair] = (
        {*gra.breaking, *gra.forming}
        if isinstance(gra, ReactionGraph | StereoReactionGraph)
        else set()
    )
    graph_bonds = set(gra.bonds) - changing
    geo_bonds = set(_perceived_bonds(geo)) - changing
    ratios = _radius_ratios(geo)
    missing = {b for b in graph_bonds - geo_bonds if ratios[b] > _BOND_CUTOFF + margin}
    extra = {b for b in geo_bonds - graph_bonds if ratios[b] < _BOND_CUTOFF - margin}
    natoms = len(gra.symbols)
    graph_pieces = _fragments(natoms, graph_bonds | changing)
    pieces = _fragments(natoms, (graph_bonds - missing) | extra | changing)
    return ConnectivityMismatches(
        missing_bonds=tuple(sorted(missing)),
        extra_bonds=tuple(sorted(extra)),
        fragments=pieces if len(pieces) > len(graph_pieces) else (),
        distant_reacting_bonds=tuple(
            b for b in sorted(changing) if ratios[b] > reacting_cutoff
        ),
    )


def _stereo_mismatches(gra: AnyGraph, geo: Geometry) -> tuple[int | AtomPair, ...]:
    """The stereo part of `geometry_mismatches`."""
    if not isinstance(gra, StereoMolGraph | StereoReactionGraph):
        return ()
    xyz = np.asarray(geo.coordinates, dtype=np.float64)
    lss: list[Stereo] = [*gra.atom_stereo, *gra.bond_stereo]
    if isinstance(gra, StereoReactionGraph):
        lss.extend(c.ts for c in gra.stereo_changes if c.ts is not None)
    sites: list[int | AtomPair] = []
    for ls in sorted(lss, key=lambda ls: _site_key(site(ls))):
        if ls.parity is None:
            continue
        measured = _ls_from_coords(ls, xyz)
        if measured.parity is not None and measured != ls:
            sites.append(site(ls))
    return tuple(sites)


def _fragments(natoms: int, bonds: set[AtomPair]) -> tuple[tuple[int, ...], ...]:
    """The connected atom groups, each sorted, ordered by their lowest atom."""
    graph = nx.Graph()
    graph.add_nodes_from(range(natoms))
    graph.add_edges_from(bonds)
    return tuple(sorted(tuple(sorted(c)) for c in nx.connected_components(graph)))
