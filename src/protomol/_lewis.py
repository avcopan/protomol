"""`_lewis(gra)`: a perceived Lewis structure, as an RDKit molecule (P43).

A graph carries no bond orders; code that needs a Lewis structure (`embed` now,
`display` later) gets one here. The interim method is autogeom's integer-program solver
(`autogeom.rd.from_connectivity`), which takes the charge and spin into account, so
radicals work; stereomol M2.4 replaces it. `_lewis_structures` gives all the tied
lowest-cost structures, which the LS rules read (P110).
"""

from collections.abc import Collection, Sequence

from autogeom import rd
from autogeom.exc import GeometryConversionError
from rdkit import Chem

from ._types import GraphError, MolGraph, StereoMolGraph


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
    try:
        return rd.from_connectivity(
            gra.symbols, gra.bonds, charge=gra.charge, spin=gra.spin
        )
    except GeometryConversionError as err:
        raise GraphError(str(err)) from err


def _lewis_structures(
    symbols: Sequence[str],
    bonds: Collection[tuple[int, int]],
    *,
    charge: int,
    spin: int,
) -> list[Chem.Mol]:
    """The tied lowest-cost Lewis structures (P110, P113), in the given atom order.

    Each is an RDKit molecule with H explicit, in its own Kekulé bond orders with
    RDKit's aromatic flags (`autogeom.rd.lewis_structures`).

    >>> from protomol import from_smiles
    >>> gra = from_smiles("C=C[C]=CC")
    >>> len(_lewis_structures(gra.symbols, gra.bonds, charge=0, spin=1))
    2

    Raises:
        GraphError: If no Lewis structure fits the bonds, charge and spin, or there
            are more than 64.
    """
    try:
        return rd.lewis_structures(symbols, bonds, charge=charge, spin=spin)
    except GeometryConversionError as err:
        raise GraphError(str(err)) from err
