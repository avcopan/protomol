"""Tests for from_smiles."""

import warnings

import pytest

import protomol as pm


def _undetermined_sites(g: pm.StereoMolGraph) -> list[int | tuple[int, int]]:
    return [pm.site(ls) for ls in (*g.atom_stereo, *g.bond_stereo) if ls.parity is None]


@pytest.mark.parametrize(
    ("smiles", "charge", "spin"),
    [
        ("C", 0, 0),
        ("[CH3]", 0, 1),
        ("[CH2]", 0, 2),
        ("[O]", 0, 2),
        ("O=O", 0, 0),
        ("[OH]", 0, 1),
        ("[NH4+]", 1, 0),
        ("C=C[CH2]", 0, 1),
    ],
)
def test_default_charge_and_spin(smiles: str, charge: int, spin: int) -> None:
    """Charge is the formal charges' sum, spin RDKit's radical electrons."""
    g = pm.from_smiles(smiles)
    assert (g.charge, g.spin) == (charge, spin)


def test_explicit_charge_and_spin() -> None:
    """An explicit charge or spin is used."""
    assert pm.from_smiles("O=O", spin=2).spin == 2
    assert pm.from_smiles("[NH4+]", charge=1).charge == 1


def test_fragments_as_drawn() -> None:
    """Each fragment has its formal charges and its radical electrons as its spin."""
    g = pm.from_smiles("[CH3].[O][O]", spin=1)
    assert g.fragments == (
        pm.Fragment(atoms=(0, 3, 4, 5), charge=0, spin=1),
        pm.Fragment(atoms=(1, 2), charge=0, spin=2),
    )
    ions = pm.from_smiles("[CH3+].[CH3-]")
    assert [(f.charge, f.spin) for f in ions.fragments] == [(1, 0), (-1, 0)]
    assert (ions.charge, ions.spin) == (0, 0)


def test_spin_is_inferred_from_fragments_only_when_unique() -> None:
    """O + H2 is a triplet; CH3 + CH3 needs a spin, and its spins couple to 0 or 2."""
    assert pm.from_smiles("[O].[H][H]").spin == 2
    with pytest.raises(pm.GraphError, match="couple to 0 or 2; give `spin`"):
        pm.from_smiles("[CH3].[CH3]")
    assert pm.from_smiles("[CH3].[CH3]", spin=0).spin == 0
    with pytest.raises(pm.GraphError, match="couple to 0 or 2, not 4"):
        pm.from_smiles("[CH3].[CH3]", spin=4)


def test_one_fragment_takes_the_given_spin() -> None:
    """A connected SMILES's one fragment has the spin given (singlet CH2)."""
    (fragment,) = pm.from_smiles("[CH2]", spin=0).fragments
    assert fragment.spin == 0


@pytest.mark.parametrize(
    ("smiles", "kwargs", "match"),
    [
        ("[CH3]", {"spin": 0}, "parity"),
        ("[NH4+]", {"charge": 0}, "formal charges"),
        ("CC.[OH]>>C[CH2].O", {}, "reaction SMILES"),
        ("C(C", {}, "parse"),
    ],
)
def test_bad_smiles_raises(smiles: str, kwargs: dict[str, int], match: str) -> None:
    """A wrong spin parity or charge, a reaction SMILES, or a bad one: GraphError."""
    with pytest.raises(pm.GraphError, match=match):
        pm.from_smiles(smiles, **kwargs)


def test_atoms_in_smiles_order() -> None:
    """Heavy atoms in SMILES order, then implicit H by parent atom, fragments too."""
    g = pm.from_smiles("OCN")
    assert g.symbols == ("O", "C", "N", "H", "H", "H", "H", "H")
    parents = [pm.neighbors(g, h)[0] for h in range(3, 8)]
    assert parents == [0, 1, 1, 2, 2]
    g = pm.from_smiles("CC.[OH]")
    assert g.symbols[:3] == ("C", "C", "O")
    assert (g.charge, g.spin) == (0, 1)


def test_bracket_h_keeps_its_position() -> None:
    """A [H] written in the SMILES keeps its place (stereomol's index rule)."""
    g = pm.from_smiles("[H]OC")
    assert g.symbols == ("H", "O", "C", "H", "H", "H")
    assert pm.neighbors(g, 0) == (1,)
    g = pm.from_smiles("C[C@@]([H])(O)F")
    assert g.symbols[2] == "H"
    assert pm.neighbors(g, 2) == (1,)


@pytest.mark.parametrize("smiles", ["C", "CC", "C=C", "N", "CC=O", "C1CC1", "c1ccccc1"])
def test_trivial_sites_are_filled(smiles: str) -> None:
    """Sites whose configurations give one graph are filled."""
    assert pm.is_determined(pm.from_smiles(smiles))


def test_meso_centres_stay_undetermined() -> None:
    """Each centre of 2,3-butanediol is stereogenic on its own."""
    assert _undetermined_sites(pm.from_smiles("CC(O)C(C)O")) == [1, 3]


# Cumulated chains (P92)


def _from_smiles_quietly(smiles: str) -> pm.StereoMolGraph:
    """from_smiles, failing on any warning (no chain LS may reach stereomolgraph)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return pm.from_smiles(smiles)


@pytest.mark.parametrize(
    ("smiles", "site", "kind", "chain", "determined"),
    [
        ("C=C=C", (0, 2), pm.AtropBond, (1,), True),  # allene: trivial
        ("CC=C=CC", (1, 3), pm.AtropBond, (2,), False),
        ("CC=C=C=CC", (1, 4), pm.PlanarBond, (2, 3), False),  # butatriene
        ("CC=C=C=C=CC", (1, 5), pm.AtropBond, (2, 3, 4), False),  # pentatetraene
    ],
)
def test_chain_ls(
    smiles: str,
    site: tuple[int, int],
    kind: type[pm.AtropBond | pm.PlanarBond],
    chain: tuple[int, ...],
    *,
    determined: bool,
) -> None:
    """A cumulated chain gets one LS between its ends: an even chain an AtropBond."""
    g = _from_smiles_quietly(smiles)
    assert len(g.bond_stereo) == 1
    ls = pm.stereo_at(g, site)
    assert isinstance(ls, kind)
    assert ls.chain == chain
    assert (ls.parity is not None) is determined


@pytest.mark.parametrize(
    ("smiles", "cis"),
    [
        ("C/C=C=C=C/C", False),
        ("C\\C=C=C=C\\C", False),
        ("C/C=C=C=C\\C", True),
        ("C(/C)=C=C=C/C", True),  # a substituent written after its end
        ("F/C(C)=C=C=C/C", False),  # F trans to the far CH3
    ],
)
def test_cumulene_directions_are_read(smiles: str, *, cis: bool) -> None:
    r"""`/` and `\` across a cumulene give cis or trans, as on a double bond (P92)."""
    g = _from_smiles_quietly(smiles)
    (ls,) = g.bond_stereo
    assert ls.chain
    assert ls.parity == 0
    symbols = [None if i is None else g.symbols[i] for i in ls.atoms]
    near_symbol = "F" if "F" in symbols else "C"
    (near,) = (k for k in (0, 1) if symbols[k] == near_symbol)
    (far,) = (k for k in (4, 5) if symbols[k] == "C")
    assert (far - near == 4) is cis  # parity 0: a is cis to c, b to d
    back = pm.from_geometry(pm.embed(g))
    assert pm.canonical_json(back) == pm.canonical_json(g)


def test_cumulene_directions_on_one_end_leave_it_undetermined() -> None:
    """A `/` on one end only, or on an allene, determines nothing."""
    for smiles in ("C/C=C=C=CC", "C/C=C=C/C"):
        (ls,) = _from_smiles_quietly(smiles).bond_stereo
        assert ls.parity is None, smiles


@pytest.mark.parametrize("smiles", ["C=C=C", "CC=C=CC", "CC=C=C=CC", "C=C=CC=C=C"])
def test_no_per_bond_ls_inside_chain(smiles: str) -> None:
    """Every bond LS is a chain LS, none on a chain's double bonds."""
    g = _from_smiles_quietly(smiles)
    assert g.bond_stereo
    assert all(ls.chain for ls in g.bond_stereo)


def test_two_chains_in_one_graph() -> None:
    """C=C=CC=C=C: two trivial allene axes, (0, 2) and (3, 5)."""
    g = _from_smiles_quietly("C=C=CC=C=C")
    assert [pm.site(ls) for ls in g.bond_stereo] == [(0, 2), (3, 5)]
    assert pm.is_determined(g)


def test_chain_in_a_ring() -> None:
    """Cyclonona-1,2-diene: each end's substituents differ, so it's undetermined."""
    g = _from_smiles_quietly("C1CCCCCC=C=C1")
    assert _undetermined_sites(g) == [(6, 8)]


@pytest.mark.parametrize("smiles", ["CC=C=O", "C=[N+]=[N-]", "O=C=O"])
def test_chain_with_a_bare_end_has_no_ls(smiles: str) -> None:
    """A ketene, diazomethane and CO2: an end without two substituents, so no LS."""
    assert not _from_smiles_quietly(smiles).bond_stereo


def test_ketenimine_axis_has_a_lone_pair_slot() -> None:
    """CC=C=NC: the bent N end has one substituent and a lone pair, as in an imine."""
    g = _from_smiles_quietly("CC=C=NC")
    ls = pm.stereo_at(g, (1, 3))
    assert isinstance(ls, pm.AtropBond)
    assert ls.chain == (2,)
    assert None in ls.atoms
    assert ls.parity is None


@pytest.mark.parametrize("smiles", ["C[N-][N+]#N", "CN=[N+]=[N-]"])
def test_azide_has_no_bond_stereo(smiles: str) -> None:
    """Methyl azide has no E/Z: its N+ is linear, though a resonance form has N=N+."""
    assert not pm.from_smiles(smiles).bond_stereo


def test_reaction_smiles_atoms_follow_map_numbers() -> None:
    """Atom k is the atom with the k-th smallest map number, on both sides."""
    g = pm.from_reaction_smiles("[H:5][O:3][H:1].[H:4]>>[H:5][O:3].[H:1][H:4]")
    assert g.symbols == ("H", "O", "H", "H")
    assert (g.breaking, g.forming) == (((0, 1),), ((0, 2),))


def test_reaction_smiles_stereo_independent_of_smiles_order() -> None:
    """Two writings of the same mapped reaction give the same graph (LS relabelled)."""
    prd = ">>[C:1]([F:2])([Cl:3])[Br:4].[H:5][O:6]"
    rxn1 = "[C@:1]([F:2])([Cl:3])([Br:4])[H:5].[O:6]" + prd
    rxn2 = "[Cl:3][C@@:1]([F:2])([Br:4])[H:5].[O:6]" + prd.replace(
        "[H:5][O:6]", "[O:6][H:5]"
    )
    g1, g2 = pm.from_reaction_smiles(rxn1), pm.from_reaction_smiles(rxn2)
    assert g1 == g2
    assert pm.reactants(g1) == pm.from_smiles("[C@](F)(Cl)(Br)[H].[O]")
    (change,) = g1.stereo_changes
    assert change.reactant is not None
    assert change.reactant.parity is not None
    assert change.ts == change.reactant  # still pyramidal at the TS (P70)


def test_reaction_smiles_spin_default_is_the_lower_side() -> None:
    """The default spin is the lower of the sides' radical counts; it can be given."""
    rxn = "[C:1]([H:2])([H:3])=[C:4]([H:5])[H:6]>>[C:1]([H:2])([H:3])[C:4]([H:5])[H:6]"
    assert pm.from_reaction_smiles(rxn).spin == 0
    assert pm.from_reaction_smiles(rxn, spin=2).spin == 2


def test_reaction_smiles_charge() -> None:
    """The charge is the formal charges' sum, and an explicit one is checked."""
    rxn = "[N+:1]([H:2])([H:3])([H:4])[H:5]>>[N:1]([H:2])([H:3])[H:4].[H+:5]"
    assert pm.from_reaction_smiles(rxn).charge == 1
    with pytest.raises(pm.GraphError, match="formal charges"):
        pm.from_reaction_smiles(rxn, charge=0)


@pytest.mark.parametrize(
    ("smiles", "match"),
    [
        ("[H:1][H:2]", "not a reaction SMILES"),
        ("[H:1][H:2]>[O:3]>[H:1].[H:2]", "agents"),
        ("[H:1][H:2]>>[H:1].[H]", "unmapped"),
        ("[CH4:1]>>[CH3:1].[H:2]", "implicit H"),
        ("[H:1][H:1]>>[H:1].[H:1]", "twice"),
        ("[H:1][H:2]>>[H:1].[H:3]", "different map numbers"),
        ("[H:1][H:2]>>[H:1].[F:2]", "symbols"),
        ("[H:1]([H:2]>>[H:1].[H:2]", "parse"),
    ],
)
def test_bad_reaction_smiles_raises(smiles: str, match: str) -> None:
    """A malformed or partly mapped reaction SMILES raises GraphError."""
    with pytest.raises(pm.GraphError, match=match):
        pm.from_reaction_smiles(smiles)
