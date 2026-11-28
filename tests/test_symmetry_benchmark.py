"""The symmetry-number benchmark sets (Experiments-SymmetryNumbers; P89, P90).

Each InChI goes through RDKit to a SMILES and `from_smiles`; one without its stereo
layers gets every stereoisomer, which must all give the expected value. A species with
a flexible ring is refused (P90). The species where |Aut| differs from the expected
value are in `known_differences.csv`, each with the reason, and are strict xfails.
"""

import csv
from pathlib import Path

import pytest
from rdkit import Chem

import protomol as pm

DATA = Path(__file__).parent / "data" / "symmetry_numbers"


def _read(name: str, column: str) -> list[tuple[str, int]]:
    with (DATA / name).open() as f:
        return [
            (r["inchi"], int(r[column])) for r in csv.DictReader(f, escapechar="\\")
        ]


with (DATA / "known_differences.csv").open() as _f:
    _KNOWN = {(r["inchi"], int(r["expected"])): r["reason"] for r in csv.DictReader(_f)}

_CASES = [
    pytest.param(
        inchi,
        sigma,
        id=f"{name.removesuffix('.csv')}-{k}",
        marks=[pytest.mark.slow]
        + (
            [pytest.mark.xfail(reason=_KNOWN[inchi, sigma], strict=True)]
            if (inchi, sigma) in _KNOWN
            else []
        ),
    )
    for name, column in (
        ("sigma.csv", "sigma_expected"),
        ("kinbot.csv", "expected_value"),
    )
    for k, (inchi, sigma) in enumerate(_read(name, column))
]


@pytest.mark.filterwarnings("ignore::UserWarning")  # deduplicate drops chain LS
@pytest.mark.parametrize(("inchi", "sigma"), _CASES)
def test_symmetry_number_benchmark(inchi: str, sigma: int) -> None:
    """|Aut| is the expected sigma, or the species has a flexible ring, refused."""
    gra = pm.from_smiles(Chem.MolToSmiles(Chem.MolFromInchi(inchi)))
    isos = [gra] if pm.is_determined(gra) else pm.stereoisomers(gra)
    try:
        values = {pm.symmetry_number(g) for g in isos}
    except pm.GraphError as err:
        refused = str(err)
    else:
        assert values == {sigma}
        return
    assert "open question 25" in refused  # a flexible ring (P90)
    assert any(len(ring) >= 4 for ring in pm.rings(gra))
