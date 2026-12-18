"""`_lewis(gra)`: a perceived Lewis structure, as an RDKit molecule (P43).

A graph carries no bond orders; code that needs a Lewis structure (`embed` now,
`display` later) gets one here. The interim method is autogeom's integer-program solver
(`autogeom.rd.from_connectivity`), which takes the charge and spin into account, so
radicals work; stereomol M2.4 replaces it. Each fragment is solved alone, with its own
charge and spin, so electrons never move between fragments (ADR 0001); a replacement
keeps this.
"""

from collections.abc import Sequence

from autogeom import rd
from autogeom.exc import GeometryConversionError
from rdkit import Chem

from ._model import GraphError
from ._types import (
    AtomPair,
    Fragment,
    MolGraph,
    StereoMolGraph,
)


def _lewis(gra: MolGraph | StereoMolGraph) -> Chem.Mol:
    """A Lewis structure of `gra`: an RDKit molecule in its atom order, H explicit.

    Each fragment is solved alone, with its own charge and spin, so electrons never
    move between fragments (ADR 0001).

    >>> from protomol import from_smiles
    >>> mol = _lewis(from_smiles("C=C[CH2]"))  # allyl: one of its two structures
    >>> sorted(b.GetBondTypeAsDouble() for b in mol.GetBonds())[-2:]
    [1.0, 2.0]
    >>> sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    1
    >>> mol = _lewis(from_smiles("[CH2]O.[CH3]", spin=0))  # two radicals, not C=[OH+]
    >>> [a.GetNumRadicalElectrons() for a in mol.GetAtoms()][:3]
    [1, 0, 1]

    Raises:
        GraphError: If no Lewis structure fits a fragment's bonds, charge and spin.
    """
    return _lewis_from_fields(gra.symbols, gra.bonds, gra.fragments)


def _lewis_from_fields(
    symbols: Sequence[str], bonds: Sequence[AtomPair], fragments: Sequence[Fragment]
) -> Chem.Mol:
    """`_lewis` of the graph with these fields, without building it.

    For a side of a reaction graph, with its `reactant_fragments` or
    `product_fragments`.

    Raises:
        GraphError: If no Lewis structure fits a fragment's bonds, charge and spin.
    """
    combined = Chem.Mol()
    order: list[int] = []  # the atoms of `combined`, as atoms of the graph
    for fragment in fragments:
        local = {atom: k for k, atom in enumerate(fragment.atoms)}
        piece = _solved(
            [symbols[i] for i in fragment.atoms],
            [(local[i], local[j]) for i, j in bonds if i in local],
            charge=fragment.charge,
            spin=fragment.spin,
        )
        combined = Chem.CombineMols(combined, piece)
        order.extend(fragment.atoms)
    position = {atom: k for k, atom in enumerate(order)}
    return Chem.RenumberAtoms(combined, [position[i] for i in range(len(symbols))])


def _solved(
    symbols: Sequence[str], bonds: Sequence[AtomPair], *, charge: int, spin: int
) -> Chem.Mol:
    """Autogeom's Lewis structure of one fragment with its charge and spin.

    Raises:
        GraphError: If no Lewis structure fits the bonds, charge and spin.
    """
    try:
        return rd.from_connectivity(symbols, bonds, charge=charge, spin=spin)
    except GeometryConversionError as err:
        raise GraphError(str(err)) from err
