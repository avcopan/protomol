"""Flexibility and the symmetry number (Phase 4, P83-P90).

`rings` and `reacting_core` read only the topology, so they take any graph. `rotors`,
`umbrellas` and `symmetry_number` read the dynamical model, the graph's LS set (P9),
so they take a stereo graph only (P83): a plain one gets its sites from a scheme
first, `rotors(low_t(g))`. A reaction
graph is read on its condensed graph (every bond, breaking and forming too).
"""

import itertools
import warnings
from typing import Annotated

import networkx as nx
from pydantic import AfterValidator, BaseModel, ConfigDict
from rdkit import Chem

from ._backend import to_smg
from ._lewis import _lewis_structures
from ._reaction import products, reactants
from ._stereo import AtropBond, PlanarBond
from ._ts import _reacting_core
from ._types import (
    _LS,
    AnyGraph,
    GraphError,
    MolGraph,
    ReactionGraph,
    StereoMolGraph,
    StereoReactionGraph,
    _nx,
    _Pair,
    _site,
    is_determined,
)
from ._vendor.stereomolgraph.algorithms.circular import color_refine_smg
from ._vendor.stereomolgraph.algorithms.isomorphism import vf2pp_all_isomorphisms

type _StereoGraph = StereoMolGraph | StereoReactionGraph

_PERIODIC_TABLE = Chem.GetPeriodicTable()
_GROUP_15 = frozenset({"N", "P", "As"})


def _sorted_atoms(atoms: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(atoms))


class Rotor(BaseModel):
    """A hindered rotor: the torsion about `axis` that turns `top` (P85, P86).

    `axis` is `(a, b)`, with the top hanging off b. For a linear chain (2-butyne's
    C≡C) a and b are the chain's outer ends, which aren't bonded. `top` is the atoms
    that turn, sorted, with no axis atom (MESS's `Group`): the smaller side by atom
    count, and on a tie the side of the higher-indexed end, so that a < b.

    >>> Rotor(axis=(0, 1), top=(7, 5, 6))
    Rotor(axis=(0, 1), top=(5, 6, 7))
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    axis: tuple[int, int]
    top: Annotated[tuple[int, ...], AfterValidator(_sorted_atoms)]


class Umbrella(BaseModel):
    """A pyramidal centre left flexible: its inversion is a double well (P87).

    `neighbors` are the centre's three neighbours, sorted (MESS's `Plane` and `Group`
    come from them).

    >>> Umbrella(center=0, neighbors=(3, 1, 2))
    Umbrella(center=0, neighbors=(1, 2, 3))
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    center: int
    neighbors: Annotated[tuple[int, int, int], AfterValidator(_sorted_atoms)]


def rings(g: AnyGraph) -> list[tuple[int, ...]]:
    """The rings of a graph: a minimum cycle basis (SSSR), sorted (P85).

    Each ring is in cycle order, from its lowest atom toward the lower of that atom's
    two ring neighbours. A reaction graph's rings are its condensed graph's, so a
    cyclic TS has its ring. Rings are fluxional in v1 (P88): no LS holds a ring's
    conformer.

    >>> from protomol import from_smiles
    >>> rings(from_smiles("C1CCCCC1"))
    [(0, 1, 2, 3, 4, 5)]
    >>> rings(from_smiles("CC"))
    []
    """
    nxg = _nx(g)
    return sorted(_cycle_order(nxg.subgraph(c)) for c in nx.minimum_cycle_basis(nxg))


def _cycle_order(ring: nx.Graph) -> tuple[int, ...]:
    """A chordless ring's atoms, from the lowest toward its lower neighbour."""
    start = min(ring)
    order = [start, min(ring[start])]
    while len(order) < len(ring):
        (nxt,) = (a for a in ring[order[-1]] if a != order[-2])
        order.append(nxt)
    return tuple(order)


def reacting_core(g: ReactionGraph | StereoReactionGraph) -> frozenset[int]:
    """The atoms CREST holds at a TS: those of the breaking and forming bonds (P67).

    For a channel with no bond change (a rotation, an inversion), the atoms of its
    changing sites: a bond's two ends, or an inverting centre.

    >>> from protomol import from_smiles, ts_graphs
    >>> sn2, _ = ts_graphs(from_smiles("CBr.[I-]"), from_smiles("CI.[Br-]"))
    >>> sorted(reacting_core(sn2))
    [0, 1, 2]

    Raises:
        TypeError: If `g` is not a reaction graph.
    """
    if not isinstance(g, ReactionGraph | StereoReactionGraph):
        msg = f"reacting_core takes a reaction graph, got {g!r}"
        raise TypeError(msg)
    return _reacting_core(g)


def rotors(g: StereoMolGraph | StereoReactionGraph) -> list[Rotor]:
    """The hindered rotors of a stereo graph, sorted by their axes' atoms (P86).

    A bond is a rotor axis when no bond LS holds it (P9), it is in no ring, each end
    has another neighbour, and neither end is linear (sp: a triple bond or two double
    bonds). A linear chain (2-butyne's C≡C, or a cumulene with no chain LS) gives one
    axis between its outer ends; a chain LS holds it. At a TS the rules run on the
    condensed graph: a ring there is rigid (a cyclic TS too), an atom is linear if it
    is sp on both sides, a transferred atom (one breaking and one forming bond, the H
    of C···H···O) is linear, and a bond LS in any slot of a change holds its bond. To
    hold another torsion, put an `AtropBond` on it.

    >>> from protomol import from_smiles
    >>> rotors(from_smiles("CC"))
    [Rotor(axis=(0, 1), top=(5, 6, 7))]
    >>> rotors(from_smiles("CC#CC"))  # one rotor across the linear chain
    [Rotor(axis=(0, 3), top=(7, 8, 9))]
    >>> rotors(from_smiles("C=C")), rotors(from_smiles("C1CCCCC1"))
    ([], [])

    Raises:
        TypeError: If `g` is not a stereo graph (`rotors(low_t(g))` gives a plain one
            its sites, P83).
        GraphError: If no Lewis structure fits a side (to find the linear atoms).
    """
    _check_stereo_graph(g, "rotors")
    nxg = _nx(g)
    linear = _linear_atoms(g)
    held = _held_bonds(g)
    bridges = {frozenset(b) for b in nx.bridges(nxg)}
    found: list[Rotor] = []
    for a in sorted(set(nxg) - linear):
        for c in sorted(nxg[a]):
            path = _linear_path(nxg, linear, a, c)
            if path is None:
                continue
            b = path[-1]
            if (
                a < b
                and nxg.degree(a) > 1
                and nxg.degree(b) > 1
                and (a, b) not in held
                and all(frozenset(p) in bridges for p in itertools.pairwise(path))
            ):
                found.append(_rotor(nxg, path))
    return sorted(found, key=lambda r: sorted(r.axis))


def _linear_path(nxg: nx.Graph, linear: set[int], a: int, c: int) -> list[int] | None:
    """The path from `a` through `c`, on through linear atoms, to a non-linear one."""
    path = [a, c]
    while path[-1] in linear:
        (nxt,) = (x for x in nxg[path[-1]] if x != path[-2])
        if nxt in path:  # a ring of linear atoms: no axis
            return None
        path.append(nxt)
    return path


def _rotor(nxg: nx.Graph, path: list[int]) -> Rotor:
    """The rotor about a path's ends: the smaller side turns (on a tie, b's side)."""
    a, b = path[0], path[-1]
    inner = path[1:-1]
    cut = nx.restricted_view(nxg, inner, [] if inner else [(a, b)])
    side_a = nx.node_connected_component(cut, a) - {a}
    side_b = nx.node_connected_component(cut, b) - {b}
    if len(side_a) < len(side_b) or (len(side_a) == len(side_b) and a > b):
        return Rotor(axis=(b, a), top=tuple(side_a))
    return Rotor(axis=(a, b), top=tuple(side_b))


def _linear_atoms(g: _StereoGraph) -> set[int]:
    """The atoms with two neighbours that are sp, on both sides of a reaction graph.

    A reaction graph's transferred atoms (exactly one breaking and one forming bond)
    are linear too.
    """
    nxg = _nx(g)
    two = {i for i in nxg if nxg.degree(i) == 2}  # noqa: PLR2004
    if isinstance(g, StereoMolGraph):
        return two & _sp_atoms(g)
    sides = _sp_atoms(reactants(g)) & _sp_atoms(products(g))
    transferred = {
        i
        for i in two
        if {nxg.edges[i, j]["change"] for j in nxg[i]} == {"breaking", "forming"}
    }
    return (two & sides) | transferred


def _sp_atoms(gra: StereoMolGraph) -> set[int]:
    """The atoms with a triple bond or two double bonds in some tied Lewis structure.

    An atom linear in some tied structure counts as linear (P116, rule (a)).
    """
    found: set[int] = set()
    for mol in _structures(gra):
        for atom in mol.GetAtoms():
            orders = [b.GetBondTypeAsDouble() for b in atom.GetBonds()]
            if 3 in orders or orders.count(2) >= 2:  # noqa: PLR2004
                found.add(atom.GetIdx())
    return found


def _structures(gra: StereoMolGraph) -> list[Chem.Mol]:
    """The tied lowest-cost Lewis structures of a species graph (P110)."""
    return _lewis_structures(gra.symbols, gra.bonds, charge=gra.charge, spin=gra.spin)


def _held_bonds(g: _StereoGraph) -> set[_Pair]:
    """The sites of the bond LS, and of the changes with a bond LS in any slot."""
    held = {_bond_site(ls) for ls in g.bond_stereo}
    if isinstance(g, StereoReactionGraph):
        held |= {
            _bond_site(ls)
            for c in g.stereo_changes
            for ls in (c.reactant, c.product, c.ts)
            if isinstance(ls, PlanarBond | AtropBond)
        }
    return held


def _bond_site(ls: PlanarBond | AtropBond) -> _Pair:
    site = _site(ls)
    assert isinstance(site, tuple)  # noqa: S101 (a bond LS's site is its ends)
    return site


def umbrellas(g: StereoMolGraph | StereoReactionGraph) -> list[Umbrella]:
    """The pyramidal centres the LS leave flexible, sorted by centre (P87).

    An umbrella is an atom with exactly three neighbours that is no atom LS's centre
    and no bond LS's end, and is either a group-15 atom with a lone pair (N, P, As:
    pyramidal, but left flexible by the scheme) or a radical carbon (`[CH3]`). A low-T
    NH3 has none, since its `Tetrahedral` holds it (P9). At a TS the condensed graph's
    neighbours and every slot of a change count, and the lone pair or radical may be
    on either side.

    >>> from protomol import from_smiles, remove_stereo
    >>> umbrellas(from_smiles("N")), umbrellas(from_smiles("[CH3]"))
    ([], [Umbrella(center=0, neighbors=(1, 2, 3))])
    >>> umbrellas(remove_stereo(from_smiles("N"), 0))  # high-T NH3: flexible
    [Umbrella(center=0, neighbors=(1, 2, 3))]

    Raises:
        TypeError: If `g` is not a stereo graph (P83).
        GraphError: If no Lewis structure fits a side.
    """
    _check_stereo_graph(g, "umbrellas")
    nxg = _nx(g)
    three = {i for i in nxg if nxg.degree(i) == 3}  # noqa: PLR2004
    centers = (three & _pyramidal_atoms(g)) - _held_atoms(g)
    return [Umbrella(center=i, neighbors=tuple(nxg[i])) for i in sorted(centers)]


def symmetry_number(g: StereoMolGraph | StereoReactionGraph) -> int:
    """The symmetry number: the number of stereo-preserving automorphisms (P89).

    It is the total, for MESS's `SymmetryFactor` with every rotor at `Symmetry 1`
    (P64). A reaction graph's is its condensed graph's. Chain LS count, so allene is 4
    (D2d). Rings are fluxional (P88), so a ring with a flexible bond is refused until a
    ring model exists (P90): its fluxional count would not match RRHO on one conformer.

    A centre or bond no LS holds is flexible too, so its inversion is counted (P91):
    isopropyl is 18 and vinyl 2, for a model that spans both forms (MESS's `Umbrella`,
    or the forms as conformers). With RRHO on one well, divide by 2 per umbrella; the
    result then includes the optical isomers (sec-butyl: 9 / 2).

    >>> from protomol import from_smiles
    >>> symmetry_number(from_smiles("C")), symmetry_number(from_smiles("CC"))
    (12, 18)
    >>> symmetry_number(from_smiles("C=C=C"))
    4

    Raises:
        TypeError: If `g` is not a stereo graph (P83).
        GraphError: If an LS is undetermined (`stereoisomers` gives the determined
            graphs, whose sigma may differ: meso against dl; an undetermined `ts` slot
            is allowed), or if a ring of 4 or more atoms has a bond no bond LS holds
            (PLAN open question 25: use an interim sigma).
    """
    _check_stereo_graph(g, "symmetry_number")
    if not is_determined(g):
        msg = (
            "symmetry_number needs every LS determined (isomers can differ in sigma); "
            "use stereoisomers(g)"
        )
        raise GraphError(msg)
    held = _held_bonds(g)
    for ring in rings(g):
        bonds = {tuple(sorted(p)) for p in itertools.pairwise((*ring, ring[0]))}
        if len(ring) >= 4 and not bonds <= held:  # noqa: PLR2004
            msg = (
                f"The ring {ring} is flexible (a bond with no bond LS), and sigma for "
                "ring conformers isn't settled yet (open question 25): use an interim "
                "sigma"
            )
            raise GraphError(msg)
    chains = [ls for ls in g.bond_stereo if ls.chain]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # to_smg drops the chain LS, kept below
        smg = to_smg(g)
    labels = color_refine_smg(smg)
    mappings = vf2pp_all_isomorphisms(
        smg,
        smg,
        stereo=True,
        stereo_change=isinstance(g, StereoReactionGraph),  # the change slots too
        atom_labels=(labels, labels),
    )
    if not chains:
        return sum(1 for _ in mappings)
    lss = set(g.bond_stereo)
    return sum(1 for m in mappings if all(_mapped(ls, m) in lss for ls in chains))


def _mapped(
    ls: PlanarBond | AtropBond, mapping: dict[int, int]
) -> PlanarBond | AtropBond:
    """The LS with its atoms moved by an automorphism (normalized by the model)."""
    atoms = tuple(None if a is None else mapping[a] for a in ls.atoms)
    chain = tuple(mapping[a] for a in ls.chain)
    return type(ls).model_validate({**dict(ls), "atoms": atoms, "chain": chain})


def _pyramidal_atoms(g: _StereoGraph) -> set[int]:
    """Group-15 atoms with a lone pair and radical carbons, on either side.

    On a side, an atom must be one in every tied Lewis structure (P116 (4)).
    """
    sides = [g] if isinstance(g, StereoMolGraph) else [reactants(g), products(g)]
    found: set[int] = set()
    for side in sides:
        found |= set.intersection(
            *(
                {i for i, atom in enumerate(mol.GetAtoms()) if _is_umbrella_atom(atom)}
                for mol in _structures(side)
            )
        )
    return found


def _is_umbrella_atom(atom: Chem.Atom) -> bool:
    """Whether an atom is a group-15 atom with a lone pair or a radical carbon."""
    symbol = atom.GetSymbol()
    radical = atom.GetNumRadicalElectrons()
    lone = (
        _PERIODIC_TABLE.GetNOuterElecs(atom.GetAtomicNum())
        - atom.GetFormalCharge()
        - atom.GetTotalValence()
        - radical
    )
    return (symbol in _GROUP_15 and lone >= 2) or (symbol == "C" and radical > 0)  # noqa: PLR2004


def _held_atoms(g: _StereoGraph) -> set[int]:
    """The centres of the atom LS and the ends of the bond LS, in any slot."""
    lss: list[_LS] = [*g.atom_stereo, *g.bond_stereo]
    if isinstance(g, StereoReactionGraph):
        lss.extend(
            ls
            for c in g.stereo_changes
            for ls in (c.reactant, c.product, c.ts)
            if ls is not None
        )
    held: set[int] = set()
    for ls in lss:
        site = _site(ls)
        held.update(site if isinstance(site, tuple) else (site,))
    return held


def _check_stereo_graph(g: object, name: str) -> None:
    """Raise `TypeError` unless `g` is a stereo graph (P83)."""
    if isinstance(g, StereoMolGraph | StereoReactionGraph):
        return
    hint = (
        f"; give it its sites first, {name}(low_t(g))"
        if isinstance(g, MolGraph | ReactionGraph)
        else ""
    )
    msg = f"{name} takes a stereo graph, got {g!r}{hint}"
    raise TypeError(msg)
