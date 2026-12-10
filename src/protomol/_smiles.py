"""`from_smiles`: RDKit parses, stereomolgraph perceives the LS (P7, P16).

The sites are read over the tied lowest-cost Lewis structures of the connectivity,
charge and spin (P110, P114), not the drawn one; the SMILES gives the parities. protomol
puts one chain LS on each cumulated chain (P15), applies the low-T rules (P54: alkenyl
radicals, pyramidal atoms and radicals, partial double bonds) over the structures
(P116), fills in the trivial sites, and checks charge and spin.
"""

import itertools
import math

import networkx as nx
from pydantic import ValidationError
from rdkit import Chem

from ._backend import from_smg, to_smg
from ._lewis import _lewis_structures
from ._reaction import reaction_graph, relabel
from ._stereo import (
    AtomStereo,
    AtropBond,
    BondStereo,
    PlanarBond,
    Tetrahedral,
    isomers,
    site,
)
from ._ts import _with_ts_slot
from ._types import (
    AnyGraph,
    GraphError,
    StereoMolGraph,
    StereoReactionGraph,
    _nx,
    neighbors,
    remove_stereo,
    stereo_at,
    with_stereo,
)
from ._vendor.stereomolgraph.rdmol2graph import RDMol2StereoMolGraph

# The tied Lewis structures stand in for the back end's resonance step (P110)
_RDMOL_TO_SMG = RDMol2StereoMolGraph(
    resonance=False, lone_pair_stereo=True, stereo_complete=False
)
_PYRAMIDAL_SYMBOLS = frozenset({"N", "P", "As", "S", "Se"})
_PYRAMIDAL_NEIGHBORS = 3
_RADICAL_HETEROATOMS = frozenset({"N", "O", "F", "Cl"})  # keep a sigma radical rigid
_CHAIN_END_SUBSTITUENTS = 2
_MAX_CONFIGURATIONS = 2**8
_MIN_TRANS_RING_SIZE = 8  # as InChI: a smaller ring holds a planar bond cis
# Single bonds with a partial double bond (P54, R6), as (end1, end2): an N with three
# neighbours, not in a 3-ring, on a C=O, C=S or N=O (amides, thioamides, carbamates,
# ureas, imides, hydroxamic acids, nitrosamines); the C-C of a vinyl carbonyl oxide
_PARTIAL_DOUBLE_BONDS = tuple(
    Chem.MolFromSmarts(smarts)
    for smarts in (
        "[NX3;+0;!a;!r3]-[$([#6]=[O,S]),$([#7;+0]=[OX1])]",
        "[#6;$([#6]=[#6])]-[#6;$([#6]=[O+]-[O-])]",
    )
)
_TETRAHEDRAL_TAGS = {
    Chem.ChiralType.CHI_TETRAHEDRAL_CW: Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW: Chem.ChiralType.CHI_TETRAHEDRAL_CW,
}


def from_smiles(
    smiles: str, charge: int | None = None, spin: int | None = None
) -> StereoMolGraph:
    r"""The stereo graph of a SMILES, with every atom explicit (stereomol's index rule).

    The atoms are the SMILES atoms in SMILES order, `[H]` atoms included where they are
    written, then the implicit H in the order of the atoms they're bonded to.

    Stereo uses the low-T scheme. Sites whose two configurations give the same graph get
    a fixed parity. Stereo elements the SMILES leaves unspecified stay undetermined
    (parity None) until `stereoisomers`. A cumulated chain gets one LS on its ends, a
    `PlanarBond` or an `AtropBond` with the inner atoms as its `chain`. A cumulene's
    `/` and `\` are read as a double bond's (`C/C=C=C=C/C` is trans); allene stereo
    has no RDKit reading, so it is never determined by the SMILES. A double bond or
    chain has stereo only if neither end is sp (linear).

    >>> gra = from_smiles("[H]OC")
    >>> gra.symbols
    ('H', 'O', 'C', 'H', 'H', 'H')
    >>> gra.atom_stereo[0].parity  # C2's Tetrahedral is trivial, so it's filled
    1

    Args:
        smiles: A species SMILES; may have several fragments ("CC.[OH]").
        charge: Checked against the sum of formal charges; default: that sum.
        spin: Unpaired electrons (2S); default: RDKit's radical-electron count
            (maximal pairing, then Hund's rule per atom: [CH2] and [O] → 2; O=O → 0).

    Raises:
        GraphError: For an unparsable SMILES, a reaction SMILES (use
            `from_reaction_smiles`, or `ts_graphs` for unmapped sides), a
            charge that differs from the formal charges, or a spin of the wrong parity.
    """
    if ">" in smiles:
        msg = f"{smiles!r} is a reaction SMILES; use `from_reaction_smiles`"
        raise GraphError(msg)
    return _perceive(Chem.AddHs(_parse(smiles)), smiles, charge=charge, spin=spin)


def from_reaction_smiles(
    smiles: str, *, charge: int | None = None, spin: int | None = None
) -> StereoReactionGraph:
    """The stereo reaction graph of an atom-mapped reaction SMILES (P62).

    Atom k is the atom with the k-th smallest map number. Each side is perceived as
    `from_smiles` does; `without_stereo` gives the `ReactionGraph`. As a reader it
    also sets the `ts` slots by the TS-slot rules, as `low_t` does (P84); where they
    allow two (the twisted TSs of a rotation), the slot is their LS undetermined.

    >>> rxn = from_reaction_smiles("[H:1][H:2].[O:3][H:4]>>[H:1].[H:2][O:3][H:4]")
    >>> rxn.symbols
    ('H', 'H', 'O', 'H')
    >>> rxn.breaking, rxn.forming
    (((0, 1),), ((1, 2),))

    Args:
        smiles: A reaction SMILES "reactants>>products" with no agents, in which every
            atom, H included, is written and mapped, and both sides have the same map
            numbers.
        charge: Checked against the sum of formal charges on each side; default: that
            sum.
        spin: Unpaired electrons (2S); default: the lower of the two sides' radical
            electron counts (`from_smiles`'s default).

    Raises:
        GraphError: For a SMILES that isn't a reaction SMILES or that RDKit can't
            parse, agents, an unmapped atom or implicit H, a map number used twice on
            a side, sides with different map numbers, symbols or charges, or a charge
            or spin `from_smiles` rejects.
    """
    sides = smiles.split(">")
    if len(sides) != 3:  # noqa: PLR2004
        msg = f"{smiles!r} is not a reaction SMILES (reactants>>products)"
        raise GraphError(msg)
    rsmi, agents, psmi = sides
    if agents:
        msg = f"{smiles!r} has agents ({agents!r}); write them on both sides"
        raise GraphError(msg)
    rmol, pmol = _parse(rsmi), _parse(psmi)
    rmap, pmap = _map_numbers(rmol, rsmi), _map_numbers(pmol, psmi)
    if sorted(rmap) != sorted(pmap):
        msg = f"The two sides of {smiles!r} have different map numbers"
        raise GraphError(msg)
    if spin is None:
        spin = min(_radical_electrons(rmol), _radical_electrons(pmol))
    rgra, pgra = (
        relabel(_perceive(mol, side, charge=charge, spin=spin), _argsort(maps))
        for mol, side, maps in ((rmol, rsmi, rmap), (pmol, psmi, pmap))
    )
    return _with_ts_slot(reaction_graph(rgra, pgra))


def _parse(smiles: str) -> Chem.Mol:
    """RDKit's molecule for a SMILES, in SMILES order, before `Chem.AddHs`.

    `[H]` atoms are kept, and the chiral tags are read as `from_smiles` documents.
    """
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        msg = f"RDKit can't parse the SMILES {smiles!r}"
        raise GraphError(msg)
    _restore_dropped_chiral_tags(mol, smiles, params)
    _keep_bond_directions(mol, smiles, params)
    _place_lone_pairs_like_implicit_hs(mol)
    return mol


# Bond properties that hold a `/` or `\` of the SMILES, for a cumulene's ends (P92)
_DIRECTION_UP = "_protomol_direction_up"  # bool: `/` (ENDUPRIGHT)
_DIRECTION_BEGIN = "_protomol_direction_begin"  # int: the atom written first


def _keep_bond_directions(
    mol: Chem.Mol, smiles: str, params: Chem.SmilesParserParams
) -> None:
    r"""Keep the `/` and `\` that RDKit's sanitization drops next to a cumulene.

    RDKit doesn't read cis/trans across a cumulated chain and clears the bond
    directions there; an unsanitized parse keeps them. Each directed bond of the
    unsanitized parse is marked on `mol`'s bond between the same atoms, for
    `_with_chain_directions`.
    """
    unsanitized_params = Chem.SmilesParserParams()
    unsanitized_params.removeHs = params.removeHs
    unsanitized_params.sanitize = False
    raw = Chem.MolFromSmiles(smiles, unsanitized_params)
    directions = (Chem.BondDir.ENDUPRIGHT, Chem.BondDir.ENDDOWNRIGHT)
    for raw_bond in raw.GetBonds():
        if raw_bond.GetBondDir() not in directions:
            continue
        begin, end = raw_bond.GetBeginAtomIdx(), raw_bond.GetEndAtomIdx()
        bond = mol.GetBondBetweenAtoms(begin, end)
        bond.SetBoolProp(_DIRECTION_UP, raw_bond.GetBondDir() == directions[0])
        bond.SetIntProp(_DIRECTION_BEGIN, begin)


def _perceive(
    mol: Chem.Mol, smiles: str, *, charge: int | None, spin: int | None
) -> StereoMolGraph:
    """`from_smiles`'s graph of `mol` (with explicit H), after its charge check."""
    formal_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    if charge is not None and charge != formal_charge:
        msg = (
            f"Charge {charge} differs from the formal charges of {smiles!r} "
            f"({formal_charge})"
        )
        raise GraphError(msg)
    if spin is None:
        spin = _radical_electrons(mol)
    return _from_rdkit_mol(mol, charge=formal_charge, spin=spin)


def _radical_electrons(mol: Chem.Mol) -> int:
    """RDKit's count of the unpaired electrons of `mol`."""
    return sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())


def _map_numbers(mol: Chem.Mol, smiles: str) -> list[int]:
    """The map numbers of `mol`'s atoms; each atom has its own, and no implicit H."""
    maps = [atom.GetAtomMapNum() for atom in mol.GetAtoms()]
    if 0 in maps:
        msg = f"{smiles!r} has an unmapped atom; map every atom, H included"
        raise GraphError(msg)
    if any(atom.GetTotalNumHs() for atom in mol.GetAtoms()):
        msg = f"{smiles!r} has implicit H; write and map every H as an atom"
        raise GraphError(msg)
    if len(set(maps)) != len(maps):
        msg = f"{smiles!r} uses a map number twice"
        raise GraphError(msg)
    return maps


def _argsort(values: list[int]) -> list[int]:
    """The indices of `values` in increasing order of value."""
    return sorted(range(len(values)), key=values.__getitem__)


def _restore_dropped_chiral_tags(
    mol: Chem.Mol, smiles: str, params: Chem.SmilesParserParams
) -> None:
    """Put back the chiral tags on N and radical C that RDKit's sanitization drops.

    RDKit keeps a tag on N only in a small ring or at a bridgehead (open question 9),
    and never on a radical C; an unsanitized parse keeps them all. Each N or radical C
    of `mol` (sanitized, same atom order) whose tag was dropped gets the tag of the
    unsanitized parse. `_with_pyramidal_lss` then drops it again where the atom isn't
    pyramidal (an amide N, a plain cyclopropyl radical, ...).
    """
    unsanitized_params = Chem.SmilesParserParams()
    unsanitized_params.removeHs = params.removeHs
    unsanitized_params.sanitize = False
    raw = Chem.MolFromSmiles(smiles, unsanitized_params)
    unspecified = Chem.ChiralType.CHI_UNSPECIFIED
    for atom, raw_atom in zip(mol.GetAtoms(), raw.GetAtoms(), strict=True):
        if (
            (atom.GetSymbol() == "N" or atom.GetNumRadicalElectrons() > 0)
            and atom.GetChiralTag() == unspecified
            and raw_atom.GetChiralTag() != unspecified
        ):
            atom.SetChiralTag(raw_atom.GetChiralTag())


def _place_lone_pairs_like_implicit_hs(mol: Chem.Mol) -> None:
    """Read a lone pair's place in a chiral centre's neighbour order like an implicit H.

    OpenSMILES says where an implicit H goes (`[C@H]`: right after the preceding atom,
    or the viewpoint if no atom precedes the centre) but not where a lone pair goes.
    Open Babel and CDK put it where an implicit H would go; RDKit puts it last. The two
    agree unless the centre starts its fragment, so there the tag is inverted:
    `[N@](C)(F)Cl` is `C[N@@](F)Cl`. A centre starts its fragment when no neighbour
    precedes it (`mol` is in SMILES order, before `AddHs`). An unpaired electron (a
    pyramidal radical centre) is read the same way.
    """
    for atom in mol.GetAtoms():
        tag = atom.GetChiralTag()
        if (
            tag in _TETRAHEDRAL_TAGS
            and atom.GetDegree() == _PYRAMIDAL_NEIGHBORS
            and atom.GetTotalNumHs() == 0
            and all(n.GetIdx() > atom.GetIdx() for n in atom.GetNeighbors())
        ):
            atom.SetChiralTag(_TETRAHEDRAL_TAGS[tag])


def _from_rdkit_mol(mol: Chem.Mol, *, charge: int, spin: int) -> StereoMolGraph:
    """The stereo graph of an RDKit molecule with explicit H, in its atom order.

    The low-T scheme `from_smiles` documents, read over the tied lowest-cost Lewis
    structures of `mol`'s connectivity, charge and spin (P110, P114, P116): `mol`'s own
    bond orders and formal charges are not read, only its chiral tags and bond
    directions. stereomolgraph perceives the LS of each structure, then come the chain
    LS, the linear-end rule, the alkenyl radicals, the pyramidal atoms and radicals,
    the partial double bonds and the trivial sites. `from_geometry` and `low_t` share
    it.
    """
    try:
        drawn = from_smg(_RDMOL_TO_SMG(mol), charge=charge, spin=spin)
        structures = _lewis_structures(
            drawn.symbols, drawn.bonds, charge=charge, spin=spin
        )
        gra = _tied_sites(drawn, structures, charge=charge, spin=spin)
        linear = set().union(*map(_linear_atoms, structures))
        chains = set().union(*map(_cumulated_chains, structures))
        for chain in sorted(chains):
            gra = _with_chain_stereo(gra, chain, linear, mol)
        gra = _without_linear_bond_stereo(gra, linear)
        gra = _without_alkenyl_radical_bond_stereo(structures, gra)
        gra = _with_pyramidal_lss(structures, gra)
        gra = _with_partial_double_bond_lss(structures, gra)
        gra = _without_three_ring_bond_stereo(structures, gra)
        return _fill_trivial_sites(gra)
    except ValidationError as err:
        raise GraphError(str(err)) from err


def _tied_sites(
    drawn: StereoMolGraph, structures: list[Chem.Mol], *, charge: int, spin: int
) -> StereoMolGraph:
    r"""The back end's LS over the tied structures, with the drawn molecule's parities.

    A bond gets an LS if it is double in some structure (P116 (1)); an atom gets one
    where `drawn` or a structure gives one. An LS of `drawn` with a parity (a chiral
    tag, or a `/` and `\` on a bond that is double in some structure) replaces the
    structures' undetermined one, and `drawn`'s atropisomeric bonds are kept.
    """
    tied = [from_smg(_RDMOL_TO_SMG(s), charge=charge, spin=spin) for s in structures]
    lss: dict[int | tuple[int, int], AtomStereo | BondStereo] = {}
    for g in tied:
        for ls in (*g.atom_stereo, *g.bond_stereo):
            if site(ls) not in lss or lss[site(ls)].parity is None:
                lss[site(ls)] = ls
    for ls in (*drawn.atom_stereo, *drawn.bond_stereo):
        key = site(ls)
        if (key not in lss and (isinstance(key, int) or isinstance(ls, AtropBond))) or (
            key in lss and ls.parity is not None
        ):
            lss[key] = ls
    bare = drawn
    for ls in (*drawn.atom_stereo, *drawn.bond_stereo):
        bare = remove_stereo(bare, site(ls))
    return with_stereo(bare, *lss.values())


def _cumulated_chains(mol: Chem.Mol) -> set[tuple[int, ...]]:
    """The maximal paths end1, inner…, end2 of ≥ 2 cumulated double bonds.

    Inner atoms have two neighbours and two double bonds each, in `mol`'s Kekulé bond
    orders (a structure of `_lewis_structures`). A path runs from its lower-numbered
    end.
    """
    double = nx.Graph()
    double.add_edges_from(
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        for bond in mol.GetBonds()
        if bond.GetBondType() == Chem.BondType.DOUBLE
    )
    inner = {
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetDegree() == 2  # noqa: PLR2004
        and double.has_node(atom.GetIdx())
        and double.degree(atom.GetIdx()) == 2  # noqa: PLR2004
    }
    chains = []
    for component in nx.connected_components(double.subgraph(inner)):
        outer = {j for i in component for j in double[i]} - component
        if len(outer) != 2:  # noqa: PLR2004  (a ring of cumulated double bonds)
            continue
        end1, end2 = sorted(outer)
        chains.append(
            tuple(nx.shortest_path(double.subgraph(component | outer), end1, end2))
        )
    return set(chains)


def _linear_atoms(mol: Chem.Mol) -> set[int]:
    """The atoms RDKit calls sp in a Lewis structure (steric number 2).

    An end of a double bond or a cumulated chain can't carry stereo if it is linear:
    =C=, or the C of a ketene. The test is "not sp" rather than "sp2", because RDKit
    calls a radical centre such as allyl's CH2 sp3, though resonance makes it planar.
    An atom linear in some tied structure counts as linear (P116, rule (a)).
    """
    sp = Chem.HybridizationType.SP
    return {atom.GetIdx() for atom in mol.GetAtoms() if atom.GetHybridization() == sp}


def _without_linear_bond_stereo(
    gra: StereoMolGraph, linear: set[int]
) -> StereoMolGraph:
    """`gra` without the bond LS (other than chain LS) that have a linear end.

    The back end finds them through a resonance form: in methyl azide written
    `C[N-][N+]#N`, the `N=N+` form puts a `PlanarBond` on CH3N-N+, though N+ is sp.
    """
    for ls in gra.bond_stereo:
        end1, end2 = ls.atoms[2:4]
        if not ls.chain and {end1, end2} & linear:
            gra = remove_stereo(gra, (end1, end2))
    return gra


def _without_alkenyl_radical_bond_stereo(
    structures: list[Chem.Mol], gra: StereoMolGraph
) -> StereoMolGraph:
    """`gra` without the bond LS on an acyclic double bond with a radical end (L1648).

    An alkenyl radical's cis and trans forms interconvert over a low barrier, so the
    low-T scheme lumps them: the bond gets no LS. So does a chain whose end is a
    radical centre (allenyl). The radical must sit on an end of the bond or chain in
    every tied structure (P116, rule (b)), and the bond be double there in one: a
    radical resonating through a bond (allyl's C1=C2, vinoxy's C=C) keeps its LS. In a
    ring the bond can't invert, and keeps it too. So does a bond whose radical C bears
    an N, O, F or Cl (P54, R5), which raises the barrier from 3 to 11-20 kcal/mol: its
    LS is a `PlanarBond` with the unpaired electron in a `None` slot.
    """
    for ls in gra.bond_stereo:
        end1, end2 = ls.atoms[2:4]
        firsts = (
            ((end1, ls.chain[0]), (end2, ls.chain[-1]))
            if ls.chain
            else ((end1, end2), (end2, end1))
        )
        if all(
            any(
                mol.GetAtomWithIdx(end).GetNumRadicalElectrons() for end in (end1, end2)
            )
            for mol in structures
        ) and any(
            _is_alkenyl_radical_end(mol, end, next_)
            for mol in structures
            for end, next_ in firsts
        ):
            gra = remove_stereo(gra, (end1, end2))
    return gra


def _is_alkenyl_radical_end(mol: Chem.Mol, end: int, next_: int) -> bool:
    """Whether `end` is a radical on an acyclic double bond to `next_` (R5)."""
    atom = mol.GetAtomWithIdx(end)
    bond = mol.GetBondBetweenAtoms(end, next_)
    return (
        atom.GetNumRadicalElectrons() > 0
        and bond.GetBondType() == Chem.BondType.DOUBLE
        and not bond.IsInRing()
        and not any(
            neighbor.GetSymbol() in _RADICAL_HETEROATOMS
            for neighbor in atom.GetNeighbors()
            if neighbor.GetIdx() != next_
        )
    )


def _chain_stereo(
    gra: StereoMolGraph, chain: tuple[int, ...], linear: set[int]
) -> PlanarBond | AtropBond | None:
    """The LS of a chain, or None unless each end is non-linear with a substituent atom.

    As for a double bond, an end's other slot may be a lone pair (`None`): the N of a
    ketenimine R-N=C=CR2, say. A `PlanarBond` for an odd number of double bonds, an
    `AtropBond` for even. The LS is undetermined, since RDKit doesn't read allene or
    cumulene stereo from a SMILES.
    """
    end1, *inner, end2 = chain
    subs = [
        tuple(i for i in neighbors(gra, end) if i != next_)
        for end, next_ in ((end1, chain[1]), (end2, chain[-2]))
    ]
    if {end1, end2} & linear or not all(
        1 <= len(sub) <= _CHAIN_END_SUBSTITUENTS for sub in subs
    ):
        return None
    (a, b), (c, d) = ((*sub, None)[:2] for sub in subs)
    kind = PlanarBond if len(inner) % 2 == 0 else AtropBond
    return kind(atoms=(a, b, end1, end2, c, d), chain=tuple(inner))


def _with_chain_stereo(
    gra: StereoMolGraph, chain: tuple[int, ...], linear: set[int], mol: Chem.Mol
) -> StereoMolGraph:
    r"""`gra` with the per-bond LS on the chain's bonds replaced by the chain LS.

    The chain LS gets its first isomer if the chain is trivial: if either end's two
    substituents are equivalent atoms. "Equivalent" is approximated by equal
    Weisfeiler-Lehman hashes of the stereo-free graph; the exact test comes with the
    canonical form (Phase 3). Otherwise a `PlanarBond` is determined by the SMILES's
    `/` and `\` at its ends, if both ends have one.
    """
    for bond in itertools.pairwise(chain):
        if stereo_at(gra, bond) is not None:
            gra = remove_stereo(gra, bond)
    ls = _chain_stereo(gra, chain, linear)
    if ls is None:
        return gra
    hashes = nx.weisfeiler_lehman_subgraph_hashes(
        _nx(gra), node_attr="symbol", iterations=len(gra.symbols)
    )
    a, b, _, _, c, d = ls.atoms
    if any(
        x is not None and y is not None and hashes[x][-1] == hashes[y][-1]
        for x, y in ((a, b), (c, d))
    ):
        ls = isomers(ls)[0]
    elif isinstance(ls, PlanarBond):
        ls = _with_chain_directions(mol, ls)
    return with_stereo(gra, ls)


def _with_chain_directions(mol: Chem.Mol, ls: PlanarBond) -> PlanarBond:
    r"""The chain `PlanarBond` set by the `/` and `\` at its ends, if both have one.

    Read as for a double bond: in `X/E`, X is below E; in `E/X`, X is above E; `\`
    the other way round. Substituents on the same side are cis.
    """
    a, b, end1, end2, c, d = ls.atoms
    up1, up2 = _is_up(mol, end1, a, b), _is_up(mol, end2, c, d)
    if up1 is None or up2 is None:
        return ls
    atoms = (a, b, end1, end2, c, d) if up1 == up2 else (a, b, end1, end2, d, c)
    return PlanarBond(atoms=atoms, parity=0, chain=ls.chain)


def _is_up(
    mol: Chem.Mol, end: int, first: int | None, second: int | None
) -> bool | None:
    """Whether `first` is above `end`, from a directed bond of either substituent."""
    for sub, other in ((first, False), (second, True)):
        if sub is None:
            continue
        bond = mol.GetBondBetweenAtoms(end, sub)
        if bond is None or not bond.HasProp(_DIRECTION_UP):
            continue
        up = bond.GetBoolProp(_DIRECTION_UP) != (
            bond.GetIntProp(_DIRECTION_BEGIN) == sub
        )
        return up != other
    return None


def _without_three_ring_bond_stereo(
    structures: list[Chem.Mol], gra: StereoMolGraph
) -> StereoMolGraph:
    """`gra` without the bond LS on a bond of a three-membered ring that is single.

    A bond keeps its LS if it is double in some tied structure (P106, P110): the ring
    holds a C=N (azirine) cis as firmly as a C=C (cyclopropene). RDKit calls the
    oxadiaziridine ring aromatic (three lone pairs make six π electrons), though its N
    are stereocentres (P54, R1), and its single bonds get no LS.
    """
    for ls in gra.bond_stereo:
        if ls.chain:
            continue
        end1, end2 = ls.atoms[2:4]
        bonds = [mol.GetBondBetweenAtoms(end1, end2) for mol in structures]
        if bonds[0].IsInRingSize(3) and all(
            bond.GetBondType() != Chem.BondType.DOUBLE for bond in bonds
        ):
            gra = remove_stereo(gra, (end1, end2))
    return gra


def _lone_pairs(atom: Chem.Atom) -> int:
    """The lone pairs of an atom in the molecule's Lewis structure."""
    outer = Chem.GetPeriodicTable().GetNOuterElecs(atom.GetAtomicNum())
    nonbonding = (
        outer
        - atom.GetFormalCharge()
        - atom.GetTotalValence()
        - atom.GetNumRadicalElectrons()
    )
    return nonbonding // 2


def _is_pi_atom(atom: Chem.Atom) -> bool:
    """Whether an atom is in a π system: aromatic, a multiple bond, or a radical.

    A tied structure keeps its Kekulé bond orders, so an aromatic ring's N-H or N-R
    (pyrrole-type) has only single bonds; its aromatic flag puts it in the π system.
    """
    return (atom.GetIsAromatic() or atom.GetNumRadicalElectrons() > 0) or any(
        bond.GetBondType() != Chem.BondType.SINGLE for bond in atom.GetBonds()
    )


def _is_pyramidal(atom: Chem.Atom) -> bool:
    """Whether an atom is a pyramidal centre of the low-T scheme (ch. L1562, L1655).

    Three neighbours and one lone pair (steric number 4), on N, P, As, S or Se: amines,
    phosphines, arsines, sulfoxides, selenoxides, and sulfonium and selenonium ions.
    The lone pair is counted in the Lewis structure, so an onium N (no lone pair) is
    not one, and a sulfoxide is one in both its S=O and S+-O- forms. An N next to a π
    system (a multiple bond or a radical centre) is conjugated and planar, or inverts
    too fast to keep: amides, anilines, enamines, nitrosamines, nitroxides and
    alpha-amino radicals.
    An N in a three-membered ring is pyramidal even then (N-acyl and N-aryl aziridines),
    so that every InChI site is a low-T site (P54, R1), even where RDKit calls the ring
    aromatic (oxadiaziridine). P, As, S and Se stay pyramidal
    when conjugated (barriers ≥ 15 kcal/mol). O+ and C- centres invert too fast and
    are never pyramidal.
    """
    if (
        atom.GetSymbol() not in _PYRAMIDAL_SYMBOLS
        or atom.GetDegree() != _PYRAMIDAL_NEIGHBORS
        or (atom.GetIsAromatic() and not atom.IsInRingSize(3))
        or _lone_pairs(atom) != 1
    ):
        return False
    if atom.GetSymbol() == "N" and not atom.IsInRingSize(3):
        return not _is_pi_atom(atom) and not any(
            _is_pi_atom(neighbor) for neighbor in atom.GetNeighbors()
        )
    return True


def _is_pyramidal_radical(atom: Chem.Atom) -> bool:
    """Whether an atom is a pyramidal radical centre of the low-T scheme (P54, R4).

    A sigma-radical C (one unpaired electron, three neighbours, single bonds, no π
    neighbour) in a three-membered ring that contains a heteroatom (oxiranyl,
    aziridinyl) or with an N, O, F or Cl substituent: these invert over ≥ 5 kcal/mol
    (oxiranyl 5-7, alpha-heteroatom 14-25). A plain cyclopropyl radical (3-4) is left
    out, like an alkenyl radical, and so is an acyclic radical centre, which is planar.
    """
    if (
        atom.GetSymbol() != "C"
        or atom.GetNumRadicalElectrons() != 1
        or atom.GetDegree() != _PYRAMIDAL_NEIGHBORS
        or not atom.IsInRingSize(3)
        or any(bond.GetBondType() != Chem.BondType.SINGLE for bond in atom.GetBonds())
        or any(_is_pi_atom(neighbor) for neighbor in atom.GetNeighbors())
    ):
        return False
    mol = atom.GetOwningMol()
    in_3_ring = (
        mol.GetAtomWithIdx(j)
        for ring in mol.GetRingInfo().AtomRings()
        if len(ring) == 3 and atom.GetIdx() in ring  # noqa: PLR2004
        for j in ring
    )
    return any(other.GetSymbol() != "C" for other in in_3_ring) or any(
        neighbor.GetSymbol() in _RADICAL_HETEROATOMS for neighbor in atom.GetNeighbors()
    )


def _with_pyramidal_lss(
    structures: list[Chem.Mol], gra: StereoMolGraph
) -> StereoMolGraph:
    """`gra` with a `Tetrahedral` with a `None` slot on exactly its pyramidal atoms.

    The pyramidal atoms are the lone-pair centres (`_is_pyramidal`) and the radical
    centres (`_is_pyramidal_radical`), whose unpaired electron takes the `None` slot,
    in every tied structure (P116 (4)): if one conjugates its lone pair or unpaired
    electron, it is delocalized. stereomolgraph gives one only for a chiral tag, which
    is kept (with its parity) on a pyramidal atom and dropped elsewhere; each other
    pyramidal atom gets an undetermined one.
    """
    pyramidal = set.intersection(
        *(
            {
                atom.GetIdx()
                for atom in mol.GetAtoms()
                if _is_pyramidal(atom) or _is_pyramidal_radical(atom)
            }
            for mol in structures
        )
    )
    mol = structures[0]
    for ls in gra.atom_stereo:
        if None in ls.atoms and ls.atoms[0] not in pyramidal:
            gra = remove_stereo(gra, ls.atoms[0])
    has_ls = {ls.atoms[0] for ls in gra.atom_stereo}
    return with_stereo(
        gra,
        *(
            Tetrahedral(
                atoms=(
                    i,
                    *(
                        neighbor.GetIdx()
                        for neighbor in mol.GetAtomWithIdx(i).GetNeighbors()
                    ),
                    None,
                )
            )
            for i in sorted(pyramidal - has_ls)
        ),
    )


def _with_partial_double_bond_lss(
    structures: list[Chem.Mol], gra: StereoMolGraph
) -> StereoMolGraph:
    """`gra` with a `PlanarBond` on each closed-shell partial double bond.

    Undetermined, except in a ring of fewer than 7 atoms, which holds it cis (lactams).

    The single bonds of `_PARTIAL_DOUBLE_BONDS` (P54, R6): an amide-like C-N or N-N
    (10-23 kcal/mol) and a vinyl carbonyl oxide's C-C (9-12), which rotate as slowly as
    a radical's resonating bond. Not neutral pi-pi conjugation (dienes, enones), N
    donors without one of those acceptors (enamines, anilines), O and S donors (esters,
    thioesters), amidines, or an N-acyl aziridine (its N is pyramidal: C-N ≈ 3). A
    bond that already has an LS keeps it. An end with one substituent (the O of a
    nitroso group) has a `None` slot. A bond is one if it matches in some tied
    structure.
    """
    sites = {
        frozenset(match): match
        for mol in structures
        for pattern in _PARTIAL_DOUBLE_BONDS
        for match in mol.GetSubstructMatches(pattern)
        if stereo_at(gra, match) is None
    }
    mol = structures[0]
    lss = []
    for end1, end2 in sites.values():
        ring = _small_ring(mol, end1, end2)
        subs = [
            # the ring neighbour first, if any
            sorted(
                (i for i in neighbors(gra, end) if i != other),
                key=lambda i: i not in ring,
            )
            for end, other in ((end1, end2), (end2, end1))
        ]
        (a, b), (c, d) = ((*sub, None)[:2] for sub in subs)
        lss.append(
            PlanarBond(atoms=(a, b, end1, end2, c, d), parity=0 if ring else None)
        )
    return with_stereo(gra, *lss)


def _small_ring(mol: Chem.Mol, end1: int, end2: int) -> set[int]:
    """The atoms of the smallest ring through bond end1-end2, if it has < 7 atoms.

    Such a ring holds a planar bond cis (a lactam's C-N), as stereomolgraph does for a
    ring double bond (`_MIN_TRANS_RING_SIZE`). Empty if there is none.
    """
    rings = [
        ring
        for ring in mol.GetRingInfo().AtomRings()
        if end1 in ring and end2 in ring and len(ring) < _MIN_TRANS_RING_SIZE
    ]
    return set(min(rings, key=len)) if rings else set()


def _fill_trivial_sites(gra: StereoMolGraph) -> StereoMolGraph:
    """Give each trivial site the parity of its first isomer.

    A site is trivial when its configurations give the same graph (stereomolgraph's
    stereo-aware isomorphism) for every configuration of the other undetermined sites:
    C1 of 1,4-dimethylcyclohexane looks trivial while C4 is undetermined, but cis and
    trans differ. Sites with twin terminal groups (CH3, CH2, C(CH3)2, =CH2) are trivial
    whatever the rest, and are filled first, so they aren't enumerated. The others are
    tested one at a time, each against every configuration of the remaining
    undetermined sites, and filled as they are found trivial. Past `_MAX_CONFIGURATIONS`
    configurations a site is tested with the other sites left undetermined instead.

    stereomolgraph can't hold a chain LS, so the chain LS are left out of the test and
    are never filled here (`_with_chain_stereo` fills the trivial ones).
    """
    chain_free = gra
    for ls in gra.bond_stereo:
        if ls.chain:
            chain_free = remove_stereo(chain_free, ls.atoms[2:4])
    twins = [
        isomers(ls)[0]
        for ls in _undetermined(chain_free)
        if _has_twin_terminal_groups(chain_free, ls)
    ]
    chain_free = with_stereo(chain_free, *twins)
    trivial = list(twins)
    for ls in _undetermined(chain_free):
        if _is_trivial(chain_free, ls):
            iso = isomers(ls)[0]
            chain_free = with_stereo(chain_free, iso)
            trivial.append(iso)
    return with_stereo(gra, *trivial)


def _undetermined(gra: StereoMolGraph) -> list[AtomStereo | BondStereo]:
    """The undetermined LS of `gra`."""
    return [ls for ls in (*gra.atom_stereo, *gra.bond_stereo) if ls.parity is None]


def _is_terminal_group(gra: AnyGraph, i: int, centre: int) -> bool:
    """Whether atom `i` on `centre` is an end atom or has only H: CH3, NH2, OH, =CH2."""
    return all(gra.symbols[j] == "H" for j in neighbors(gra, i) if j != centre)


def _has_twin_terminal_groups(gra: AnyGraph, ls: AtomStereo | BondStereo) -> bool:
    """Whether a centre of `ls` has two equal terminal groups (same atom, same H count).

    Swapping the two groups maps the graph onto itself whatever the other sites, so
    the site is trivial.
    """
    if isinstance(ls, PlanarBond | AtropBond):
        a, b, end1, end2, c, d = ls.atoms
        groups = [(end1, (a, b)), (end2, (c, d))]
    else:
        groups = [(ls.atoms[0], ls.atoms[1:])]
    for centre, subs in groups:
        keys = [
            (gra.symbols[i], len(neighbors(gra, i)))
            for i in subs
            if i is not None and _is_terminal_group(gra, i, centre)
        ]
        if len(keys) != len(set(keys)):
            return True
    return False


def _is_trivial(gra: StereoMolGraph, ls: AtomStereo | BondStereo) -> bool:
    """Whether every configuration of `ls` gives the same graph, whatever the others.

    "The others" are the other undetermined sites of `gra`, each in each of its
    configurations, up to `_MAX_CONFIGURATIONS` in all; past that, they are left
    undetermined.
    """
    others = [isomers(other) for other in _undetermined(gra) if other != ls]
    if math.prod(len(isos) for isos in others) > _MAX_CONFIGURATIONS:
        others = []
    isos = isomers(ls)
    for config in itertools.product(*others):
        base = with_stereo(gra, *config)
        smg0, *smgs = (to_smg(with_stereo(base, iso)) for iso in isos)
        if any(smg != smg0 for smg in smgs):
            return False
    return True
