"""Tests for the graph-geometry checks an assigned graph goes through.

`with_measured_parities` corrects a graph's stereo at its own sites,
`connectivity_changes` compares a species graph's bonds with perception, and
`saddle_point_mismatches` checks a reaction graph against a saddle point.
"""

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


# connectivity_changes: ethane's C0-C1 (radius sum 1.5 A) pulled apart, CH3 by CH3

ETHANE = pm.from_smiles("CC")
ETHANE_SPLIT = ((0, 2, 3, 4), (1, 5, 6, 7))
NO_CHANGES = pm.ConnectivityChanges(
    missing_bonds=(),
    extra_bonds=(),
    borderline_missing_bonds=(),
    borderline_extra_bonds=(),
    fragments=(),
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
            {"borderline_missing_bonds": ((0, 1),), "fragments": ETHANE_SPLIT},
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
            {"borderline_extra_bonds": ((0, 1),)},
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
        "borderline-missing",
        "narrow-margin",
        "borderline-extra",
        "wrong-bond",
        "own-fragments",
    ],
)
def test_connectivity_changes_sorts_each_disagreement(
    gra: pm.MolGraph,
    geo: ag.Geometry,
    margin: float,
    expected: dict[str, tuple[object, ...]],
) -> None:
    """Clear and borderline (1.3 ± `margin` times the radius sum) bonds; new fragments.

    A C-C bond at 2.5 A is 1.67 times the sum, so clearly missing; at 1.35 times it is
    borderline unless `margin` is under 0.05. A graph's own fragments aren't reported.
    """
    changes = pm.connectivity_changes(gra, geo, margin=margin)
    assert changes == replace(NO_CHANGES, **expected)
    assert bool(changes) is bool(expected)


def test_connectivity_changes_takes_a_species_graph() -> None:
    """A reaction graph is checked with `saddle_point_mismatches` instead."""
    ts = pm.examples.abstraction_ts()
    with pytest.raises(TypeError):
        pm.connectivity_changes(ts, pm.embed(pm.reactants(ts)))  # ty: ignore[invalid-argument-type]


# saddle_point_mismatches: ethane + OH, with H3 between C0 (breaking) and O2 (forming)

ABSTRACTION = pm.examples.abstraction_ts()
# The graph for H4's abstraction instead of H3's
OTHER_H = pm.ReactionGraph(
    symbols=ABSTRACTION.symbols,
    bonds=[*(b for b in ABSTRACTION.bonds if b != (2, 3)), (2, 4)],
    spin=ABSTRACTION.spin,
    reactant_fragments=ABSTRACTION.reactant_fragments,
    product_fragments=[
        pm.Fragment(atoms=(0, 1, 3, 5, 6, 7, 8), charge=0, spin=1),
        pm.Fragment(atoms=(2, 4, 9), charge=0, spin=0),
    ],
    breaking=[(0, 4)],
    forming=[(2, 4)],
)
NO_MISMATCHES = pm.SaddlePointMismatches(
    distant_forming_bonds=(),
    unstretched_breaking_bonds=(),
    severed_breaking_bonds=(),
)
DEFAULT_RANGE = (1.05, 2.0)


def _abstraction_at(c_h: float, h_o: float = 1.25) -> ag.Geometry:
    """H3 at `c_h` A from C0 along their bond, O2 `h_o` A beyond it, H9 to the side."""
    geo = pm.embed(pm.reactants(ABSTRACTION))
    xyz = np.array(geo.coordinates)
    axis = (xyz[3] - xyz[0]) / np.linalg.norm(xyz[3] - xyz[0])
    xyz[3] = xyz[0] + c_h * axis
    xyz[2] = xyz[3] + h_o * axis
    side = np.cross(axis, [0.0, 0.0, 1.0])
    xyz[9] = xyz[2] + 0.97 * side / np.linalg.norm(side)
    return ag.Geometry(symbols=geo.symbols, coordinates=xyz, charge=0, spin=1)


@pytest.mark.parametrize(
    ("gra", "geo", "reacting_range", "expected"),
    [
        (ABSTRACTION, _abstraction_at(1.3), DEFAULT_RANGE, {}),
        (ts_graph("MR_3080_0"), ts_geometry("MR_3080_0"), DEFAULT_RANGE, {}),
        (
            OTHER_H,
            _abstraction_at(1.3),
            DEFAULT_RANGE,
            {
                "distant_forming_bonds": ((2, 4),),
                "unstretched_breaking_bonds": ((0, 4),),
            },
        ),
        (
            ABSTRACTION,
            _abstraction_at(2.4, h_o=1.0),
            DEFAULT_RANGE,
            {"severed_breaking_bonds": ((0, 3),)},
        ),
        (
            ABSTRACTION,
            _abstraction_at(1.3),
            (1.3, 2.0),
            {"unstretched_breaking_bonds": ((0, 3),)},
        ),
    ],
    ids=[
        "partial-c-h",
        "rgd1-ring-closure",
        "other-hydrogen",
        "severed",
        "narrow-range",
    ],
)
def test_saddle_point_mismatches_sorts_each_disagreement(
    gra: pm.ReactionGraph,
    geo: ag.Geometry,
    reacting_range: tuple[float, float],
    expected: dict[str, tuple[object, ...]],
) -> None:
    """Forming bonds not between nearest atoms, and breaking bonds not partial.

    A partial C-H at 1.3 A (1.21 times the radius sum) is stretched; at 2.4 A (2.2
    times) it is severed. In the graph for H4's abstraction, the O came in on H3, and
    C0-H4 is whole.
    """
    result = pm.saddle_point_mismatches(gra, geo, reacting_range=reacting_range)
    assert result == replace(NO_MISMATCHES, **expected)
    assert bool(result) is bool(expected)


def test_saddle_point_mismatches_takes_a_reaction_graph() -> None:
    """A species graph is checked with `connectivity_changes` instead."""
    with pytest.raises(TypeError):
        pm.saddle_point_mismatches(ETHANE, pm.embed(ETHANE))  # ty: ignore[invalid-argument-type]
