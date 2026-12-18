"""Tests for the package's public namespace."""

import ast
import doctest
import importlib
import inspect
import pkgutil
from pathlib import Path

import pytest

import protomol as pm


def test_public_names_report_protomol_as_their_module() -> None:
    """Each public type or function says `protomol`, not its private module."""
    for name in pm.__all__:
        obj = getattr(pm, name)
        if isinstance(obj, type) or callable(obj):
            assert obj.__module__ == "protomol", name


def test_reader_options_are_keyword_only() -> None:
    """`from_smiles` and `from_geometry` take their options by keyword only."""
    with pytest.raises(TypeError, match="positional"):
        pm.from_smiles("[H][H]", 0)  # ty: ignore[too-many-positional-arguments]
    geo = pm.embed(pm.from_smiles("[H][H]"))
    with pytest.raises(TypeError, match="positional"):
        pm.from_geometry(geo, None)  # ty: ignore[too-many-positional-arguments]


@pytest.mark.parametrize(
    "cls",
    [
        pm.Tetrahedral,
        pm.SquarePlanar,
        pm.TrigonalBipyramidal,
        pm.Octahedral,
        pm.PlanarBond,
        pm.AtropBond,
        pm.StereoChange,
        pm.Rotor,
        pm.Umbrella,
    ],
)
def test_public_models_raise_graph_error(cls: type) -> None:
    """Every public model's constructor raises GraphError, as the graphs' do."""
    with pytest.raises(pm.GraphError):
        cls(atoms="x", chain="x", axis="x", center="x")


def test_every_docstring_example_is_collected() -> None:
    """The doctest finder, searching as pytest does, reaches every example.

    The finder skips an object whose `__module__` isn't the module it searches, so
    giving the public names `protomol` as their module could drop examples silently.
    Every docstring with a `>>>` in the source must be found the way pytest searches:
    in each module, and in `protomol` for the re-exported names.
    """
    finder = doctest.DocTestFinder()
    names = [i.name for i in pkgutil.iter_modules(pm.__path__) if i.name != "_vendor"]
    modules = [pm, *(importlib.import_module(f"protomol.{name}") for name in names)]
    collected = {
        inspect.cleandoc(t.docstring or "")
        for m in modules
        for t in finder.find(m)
        if t.examples
    }
    written = {
        doc
        for m in modules
        for node in ast.walk(ast.parse(Path(m.__file__ or "").read_text()))
        if isinstance(node, _DOCUMENTED)
        and (doc := ast.get_docstring(node))
        and ">>>" in doc
    }
    assert written - collected == set()


_DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
