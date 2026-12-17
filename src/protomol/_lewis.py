"""`_lewis(gra)`: a perceived Lewis structure, as an RDKit molecule (P43).

A graph carries no bond orders; code that needs a Lewis structure (`embed` now,
`display` later) gets one here. The interim method is autogeom's integer-program solver
(`autogeom.rd.from_connectivity`), which takes the charge and spin into account, so
radicals work; stereomol M2.4 replaces it.
"""

from collections.abc import Sequence

from autogeom import rd
from autogeom.exc import GeometryConversionError
from rdkit import Chem

from ._types import (
    _ATOMIC_NUMBER,
    AtomPair,
    Fragment,
    GraphError,
    MolGraph,
    StereoMolGraph,
    _components,
    _coupled_spins,
)


def _lewis(gra: MolGraph | StereoMolGraph) -> Chem.Mol:
    """A Lewis structure of `gra`: an RDKit molecule in its atom order, H explicit.

    >>> from protomol import from_smiles
    >>> mol = _lewis(from_smiles("C=C[CH2]"))  # allyl: one of its two structures
    >>> sorted(b.GetBondTypeAsDouble() for b in mol.GetBonds())[-2:]
    [1.0, 2.0]
    >>> sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    1

    Raises:
        GraphError: If no Lewis structure fits the bonds, charge and spin.
    """
    return _lewis_of(gra.symbols, gra.bonds, charge=gra.charge, spin=gra.spin)


def _lewis_of(
    symbols: Sequence[str], bonds: Sequence[AtomPair], *, charge: int, spin: int
) -> Chem.Mol:
    """`_lewis` of the graph with these fields, without building it.

    For a side of a reaction graph, which has no fragments yet (protomol#22).

    Raises:
        GraphError: If no Lewis structure fits the bonds, charge and spin.
    """
    try:
        return rd.from_connectivity(symbols, bonds, charge=charge, spin=spin)
    except GeometryConversionError as err:
        raise GraphError(str(err)) from err


def _fragments_as_drawn(mol: Chem.Mol, spin: int | None) -> tuple[Fragment, ...]:
    """The fragments of an RDKit molecule with explicit H, as its Lewis structure has.

    Each fragment's charge is the sum of its formal charges and its spin the number of
    its radical electrons; the one fragment of a connected molecule takes `spin`, if
    given, since a total spin below the radical count is an open-shell state.
    """
    pieces = Chem.GetMolFrags(mol)
    if len(pieces) == 1 and spin is not None:
        (atoms,) = pieces
        charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
        return (Fragment(atoms=atoms, charge=charge, spin=spin),)
    atoms_ = list(mol.GetAtoms())
    return tuple(
        Fragment(
            atoms=atoms,
            charge=sum(atoms_[i].GetFormalCharge() for i in atoms),
            spin=sum(atoms_[i].GetNumRadicalElectrons() for i in atoms),
        )
        for atoms in pieces
    )


def _stopgap_fragments(
    symbols: Sequence[str], bonds: Sequence[AtomPair], *, charge: int, spin: int
) -> tuple[Fragment, ...]:
    """Guessed fragments, for a graph built from a source without them.

    A reaction graph's side and a geometry have only the totals until protomol#21 and
    #22 give them fragments and remove this; ADR 0001 rules the guess out. A connected
    graph needs none. Otherwise each piece is neutral with its lowest spin if those
    give the totals (singlet CH3 + CH2OH stays two radicals), and else as a Lewis
    structure of the whole graph has it (I⁻ + CH3Br, triplet CH3 + O2).

    Raises:
        GraphError: If neither gives the totals and no Lewis structure fits.
    """
    pieces = _components(len(symbols), bonds)
    if len(pieces) <= 1:
        return tuple(
            Fragment(atoms=atoms, charge=charge, spin=spin) for atoms in pieces
        )
    neutral = tuple(
        Fragment(atoms=atoms, charge=0, spin=_electrons(symbols, atoms) % 2)
        for atoms in pieces
    )
    if charge == 0 and spin in _coupled_spins([f.spin for f in neutral]):
        return neutral
    lewis = _lewis_of(symbols, bonds, charge=charge, spin=spin)
    return _fragments_as_drawn(lewis, spin=spin)


def _electrons(symbols: Sequence[str], atoms: Sequence[int]) -> int:
    """The electrons of the neutral atoms."""
    return sum(_ATOMIC_NUMBER[symbols[i]] for i in atoms)
