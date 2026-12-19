"""Tests for the graph-geometry checks an assigned graph goes through.

`with_measured_parities` corrects a graph's stereo at its own sites, and
`geometry_mismatches` reports where a graph and a geometry disagree: here its
connectivity part, on species graphs and saddle points (its stereo part is tested with
the parity readers in test_geometry.py).
"""

from collections.abc import Callable
from dataclasses import replace

import autogeom as ag
import numpy as np
import pytest

import protomol as pm

from .ts_points import ts_geometry, ts_graph

# with_measured_parities

EPIMER = pm.embed(pm.from_smiles(r"C[C@H](O)/C=C\C"))
FLAT_NH3 = ag.Geometry(
    symbols=["N", "H", "H", "H"],
    coordinates=[[0, 0, 0], [1.0, 0, 0], [-0.5, 0.866, 0], [-0.5, -0.866, 0]],
    charge=0,
    spin=0,
)
NH3 = pm.from_geometry(
    pm.embed(pm.MolGraph(symbols=FLAT_NH3.symbols, bonds=[(0, 1), (0, 2), (0, 3)]))
)
NH3_INVERTED = pm.with_stereo(NH3, *(pm.invert(ls) for ls in NH3.atom_stereo))


def test_with_measured_parities_keeps_the_reacting_slots() -> None:
    """On a reaction graph, an unchanged LS is corrected; a stereo change never is."""
    name = "MR_3080_0"  # propanal -> 2-methyloxirane
    geo = ts_geometry(name)
    srg = pm.with_parities(pm.low_t(ts_graph(name)), geo)
    ch3, ring = pm.stereo_at(srg, 1), pm.stereo_at(srg, 2)
    assert isinstance(ch3, pm.Tetrahedral)
    assert isinstance(ring, pm.StereoChange)
    assert ring.product is not None
    assert ring.ts is not None
    flipped_ring = pm.StereoChange(
        reactant=ring.reactant,
        product=pm.invert(ring.product),
        ts=pm.invert(ring.ts),
    )
    wrong = pm.with_stereo(srg, pm.invert(ch3), flipped_ring)
    corrected, changed = pm.with_measured_parities(wrong, geo)
    assert changed == (1,)
    assert corrected == pm.with_stereo(srg, flipped_ring)


@pytest.mark.parametrize(
    ("gra", "geo"),
    [
        (pm.without_stereo(pm.examples.species()), EPIMER),
        (pm.from_smiles("CC(O)C=CC"), EPIMER),
        (NH3, FLAT_NH3),
        (NH3_INVERTED, FLAT_NH3),
    ],
    ids=["plain", "undetermined", "flat-centre", "flat-centre-inverted"],
)
def test_with_measured_parities_leaves_what_it_cannot_correct(
    gra: pm.MolGraph | pm.StereoMolGraph, geo: ag.Geometry
) -> None:
    """A plain graph, an undetermined parity, a parity a flat centre can't decide."""
    assert pm.with_measured_parities(gra, geo) == (gra, ())


def test_with_measured_parities_needs_the_graphs_atoms() -> None:
    """The geometry must have the graph's atoms, in order."""
    with pytest.raises(pm.GraphError):
        pm.with_measured_parities(pm.from_smiles("OC"), pm.embed(pm.from_smiles("CO")))


# geometry_mismatches, connectivity: ethane's C0-C1 (radius sum 1.5 A) pulled apart

ETHANE = pm.from_smiles("CC")
ETHANE_SPLIT = ((0, 2, 3, 4), (1, 5, 6, 7))
AGREE = pm.ConnectivityMismatches(
    missing_bonds=(), extra_bonds=(), fragments=(), distant_reacting_bonds=()
)


def _ethane_at(length: float) -> ag.Geometry:
    """Ethane with its C1 methyl moved along the C-C axis to `length` (A)."""
    geo = pm.embed(ETHANE)
    xyz = np.array(geo.coordinates)
    axis = xyz[1] - xyz[0]
    shift = (length / np.linalg.norm(axis) - 1.0) * axis
    xyz[[1, 5, 6, 7]] += shift
    return ag.Geometry(symbols=geo.symbols, coordinates=xyz, charge=0, spin=0)


def _h_pair_at(ratio: float) -> ag.Geometry:
    """Two H atoms `ratio` times their covalent-radius sum (0.64 A) apart."""
    xyz = [[0.0, 0.0, 0.0], [0.0, 0.0, ratio * 0.64]]
    return ag.Geometry(symbols=["H", "H"], coordinates=xyz, charge=0, spin=0)


@pytest.mark.parametrize(
    ("gra", "geo", "margin", "expected"),
    [
        (
            ETHANE,
            _ethane_at(2.5),
            0.1,
            {"missing_bonds": ((0, 1),), "fragments": ETHANE_SPLIT},
        ),
        (
            ETHANE,
            _ethane_at(1.35 * 1.5),
            0.1,
            {},
        ),
        (
            ETHANE,
            _ethane_at(1.35 * 1.5),
            0.02,
            {"missing_bonds": ((0, 1),), "fragments": ETHANE_SPLIT},
        ),
        (
            pm.MolGraph(
                symbols=["H", "H"],
                bonds=[],
                spin=2,
                fragments=[
                    pm.Fragment(atoms=(0,), charge=0, spin=1),
                    pm.Fragment(atoms=(1,), charge=0, spin=1),
                ],
            ),
            _h_pair_at(1.25),
            0.1,
            {},
        ),
        (
            pm.MolGraph(
                symbols=["H", "H"],
                bonds=[],
                spin=2,
                fragments=[
                    pm.Fragment(atoms=(0,), charge=0, spin=1),
                    pm.Fragment(atoms=(1,), charge=0, spin=1),
                ],
            ),
            _h_pair_at(1.1),
            0.1,
            {"extra_bonds": ((0, 1),)},
        ),
        (
            pm.MolGraph(symbols=["O", "H", "H"], bonds=[(0, 1), (1, 2)], spin=0),
            pm.embed(pm.MolGraph(symbols=["O", "H", "H"], bonds=[(0, 1), (0, 2)])),
            0.1,
            {"missing_bonds": ((1, 2),), "extra_bonds": ((0, 2),)},
        ),
        (pm.from_smiles("C.C"), pm.embed(pm.from_smiles("C.C")), 0.1, {}),
    ],
    ids=[
        "severed",
        "near-cutoff-missing",
        "narrow-margin",
        "near-cutoff-extra",
        "extra",
        "wrong-bond",
        "own-fragments",
    ],
)
def test_geometry_mismatches_connectivity_of_a_species(
    gra: pm.MolGraph,
    geo: ag.Geometry,
    margin: float,
    expected: dict[str, tuple[object, ...]],
) -> None:
    """Bonds clearly (beyond 1.3 ± `margin` times the radius sum) missing or extra.

    A C-C bond at 2.5 A is 1.67 times the sum, so missing; at 1.35 times it agrees
    unless `margin` is under 0.05. A graph's own fragments aren't reported.
    """
    result = pm.geometry_mismatches(gra, geo, margin=margin).connectivity
    assert result == replace(AGREE, **expected)


# geometry_mismatches, connectivity of a saddle point: ethane + OH, with H3 between C0
# (breaking) and O2 (forming), and H9 on O2

ABSTRACTION = pm.examples.abstraction_ts()
ABSTRACTION_SPLIT = ((0, 1, 2, 3, 4, 5, 6, 7, 8), (9,))


def _abstraction_at(c_h: float, h_o: float = 1.25, o_h: float = 0.97) -> ag.Geometry:
    """H3 at `c_h` A from C0 along their bond, O2 `h_o` A beyond it, H9 to the side.

    H9 is `o_h` A from O2.
    """
    geo = pm.embed(pm.reactants(ABSTRACTION))
    xyz = np.array(geo.coordinates)
    axis = (xyz[3] - xyz[0]) / np.linalg.norm(xyz[3] - xyz[0])
    xyz[3] = xyz[0] + c_h * axis
    xyz[2] = xyz[3] + h_o * axis
    side = np.cross(axis, [0.0, 0.0, 1.0])
    xyz[9] = xyz[2] + o_h * side / np.linalg.norm(side)
    return ag.Geometry(symbols=geo.symbols, coordinates=xyz, charge=0, spin=1)


@pytest.mark.parametrize(
    ("gra", "geo", "reacting_cutoff", "expected"),
    [
        (ABSTRACTION, _abstraction_at(1.3), 2.0, {}),
        (ts_graph("MR_3080_0"), ts_geometry("MR_3080_0"), 2.0, {}),
        (ABSTRACTION, _abstraction_at(1.09, h_o=0.97), 2.0, {}),
        (
            ABSTRACTION,
            _abstraction_at(2.4, h_o=1.0),
            2.0,
            {"distant_reacting_bonds": ((0, 3),)},
        ),
        (
            ABSTRACTION,
            _abstraction_at(1.3, h_o=3.0),
            2.0,
            {"distant_reacting_bonds": ((2, 3),)},
        ),
        (
            ABSTRACTION,
            _abstraction_at(1.3),
            1.25,
            {"distant_reacting_bonds": ((2, 3),)},
        ),
        (
            ABSTRACTION,
            _abstraction_at(1.3, o_h=2.5),
            2.0,
            {"missing_bonds": ((2, 9),), "fragments": ABSTRACTION_SPLIT},
        ),
        (ABSTRACTION, _abstraction_at(1.3, o_h=1.35 * 0.95), 2.0, {}),
    ],
    ids=[
        "partial-c-h",
        "rgd1-ring-closure",
        "full-bonds",
        "severed-breaking",
        "distant-forming",
        "narrow-cutoff",
        "severed-other-bond",
        "near-cutoff-other-bond",
    ],
)
def test_geometry_mismatches_connectivity_of_a_saddle_point(
    gra: pm.ReactionGraph | pm.StereoReactionGraph,
    geo: ag.Geometry,
    reacting_cutoff: float,
    expected: dict[str, tuple[object, ...]],
) -> None:
    """The other bonds as on a species; breaking and forming bonds near enough.

    A breaking or forming bond is reported only beyond `reacting_cutoff` times the
    radius sum, however full: C0-H3 at 2.4 A is 2.2 times, O2-H3 at 3.0 A 3.2 times
    (at 1.25 A, 1.32 times). O2-H9 (radius sum 0.95 A) at 2.5 A is missing and splits
    H9 off; the breaking and forming bonds count as bonds for the fragments, so a far
    one splits nothing.
    """
    result = pm.geometry_mismatches(
        gra, geo, reacting_cutoff=reacting_cutoff
    ).connectivity
    assert result == replace(AGREE, **expected)


@pytest.mark.parametrize(
    ("connectivity", "stereo", "expected"),
    [
        (AGREE, (), False),
        (replace(AGREE, distant_reacting_bonds=((0, 1),)), (), True),
        (AGREE, (1,), True),
    ],
    ids=["agree", "connectivity", "stereo"],
)
def test_geometry_mismatches_is_true_where_they_disagree(
    connectivity: pm.ConnectivityMismatches,
    stereo: tuple[int, ...],
    expected: bool,  # noqa: FBT001
) -> None:
    """True when any field of either part is non-empty."""
    result = pm.GeometryMismatches(connectivity=connectivity, stereo=stereo)
    assert bool(result) is expected


# An LS kind with no coordinate reader: SquarePlanar, Octahedral

_AXES = [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
_SQUARE = (0, 1, 2, 3, 4)
_OCTAHEDRON = (0, 1, 2, 3, 4, 5, 6)
_DETERMINED = [
    pm.SquarePlanar(atoms=_SQUARE, parity=0),
    pm.Octahedral(atoms=_OCTAHEDRON, parity=1),
]
_UNDETERMINED = [pm.SquarePlanar(atoms=_SQUARE), pm.Octahedral(atoms=_OCTAHEDRON)]
_KINDS = ["square-planar", "octahedral"]


def _unread_centre(
    ls: pm.SquarePlanar | pm.Octahedral,
) -> tuple[pm.StereoMolGraph, ag.Geometry]:
    """A centre with `ls` and a geometry laid out along the axes."""
    nbrs = len(ls.atoms) - 1
    symbols = ["S", "F", "Cl", "Br", "I", "F", "Cl"][: nbrs + 1]
    gra = pm.StereoMolGraph(
        symbols=symbols,
        bonds=[(0, i) for i in range(1, nbrs + 1)],
        atom_stereo=[ls],
        spin=0,
    )
    coords = [[0.0, 0.0, 0.0], *np.multiply(1.8, _AXES[:nbrs]).tolist()]
    geo = ag.Geometry(symbols=symbols, coordinates=coords, charge=0, spin=0)
    return gra, geo


@pytest.mark.parametrize("ls", _DETERMINED, ids=_KINDS)
@pytest.mark.parametrize("read", [pm.geometry_mismatches, pm.with_measured_parities])
def test_a_determined_ls_with_no_reader_raises(
    read: Callable[..., object], ls: pm.SquarePlanar | pm.Octahedral
) -> None:
    """The check and the correction raise on an LS no reader covers, never skip it."""
    gra, geo = _unread_centre(ls)
    with pytest.raises(NotImplementedError, match=ls.kind):
        read(gra, geo)


@pytest.mark.parametrize("ls", _UNDETERMINED, ids=_KINDS)
def test_with_parities_raises_on_an_ls_with_no_reader(
    ls: pm.SquarePlanar | pm.Octahedral,
) -> None:
    """The fill raises on an undetermined LS no reader covers."""
    gra, geo = _unread_centre(ls)
    with pytest.raises(NotImplementedError, match=ls.kind):
        pm.with_parities(gra, geo)


@pytest.mark.parametrize("ls", _DETERMINED, ids=_KINDS)
def test_with_parities_leaves_a_determined_ls_with_no_reader(
    ls: pm.SquarePlanar | pm.Octahedral,
) -> None:
    """A determined LS isn't read by the fill, so its kind needs no reader."""
    gra, geo = _unread_centre(ls)
    assert pm.with_parities(gra, geo) == gra
