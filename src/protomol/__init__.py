"""protomol: placeholder graph types for AutoStorage and AutoEngine."""

__version__ = "0.0.7"

from types import FunctionType

from . import examples
from ._canon import (
    canonical_direction,
    canonical_enantiomer,
    canonical_form,
    canonical_json,
    enantiomer,
    is_chiral,
)
from ._ccv import ts_graphs
from ._checks import (
    ConnectivityChanges,
    SaddlePointMismatches,
    connectivity_changes,
    saddle_point_mismatches,
    with_measured_parities,
)
from ._compare import deduplicate, isomorphism
from ._display import display
from ._flex import (
    Rotor,
    Umbrella,
    reacting_core,
    rings,
    rotors,
    symmetry_number,
    umbrellas,
)
from ._fragments import combine, split
from ._geometry import (
    GeometryMismatches,
    embed,
    from_geometry,
    geometry_mismatches,
    with_parities,
)
from ._isomers import stereoisomers, transition_state
from ._json import from_json, to_json
from ._low_t import low_t
from ._model import GraphError
from ._reaction import (
    products,
    reactants,
    reaction_graph,
    relabel,
    reverse,
    without_stereo,
)
from ._smiles import from_reaction_smiles, from_smiles
from ._stereo import (
    AtomStereo,
    AtropBond,
    BondStereo,
    Octahedral,
    PlanarBond,
    SquarePlanar,
    Stereo,
    StereoChange,
    Tetrahedral,
    TrigonalBipyramidal,
    invert,
    isomers,
    site,
)
from ._types import (
    AnyGraph,
    AtomPair,
    Fragment,
    MolGraph,
    ReactionGraph,
    StereoMolGraph,
    StereoReactionGraph,
    is_determined,
    neighbors,
    remove_stereo,
    stereo_at,
    with_stereo,
)

__all__ = [
    "AnyGraph",
    "AtomPair",
    "AtomStereo",
    "AtropBond",
    "BondStereo",
    "ConnectivityChanges",
    "Fragment",
    "GeometryMismatches",
    "GraphError",
    "MolGraph",
    "Octahedral",
    "PlanarBond",
    "ReactionGraph",
    "Rotor",
    "SaddlePointMismatches",
    "SquarePlanar",
    "Stereo",
    "StereoChange",
    "StereoMolGraph",
    "StereoReactionGraph",
    "Tetrahedral",
    "TrigonalBipyramidal",
    "Umbrella",
    "canonical_direction",
    "canonical_enantiomer",
    "canonical_form",
    "canonical_json",
    "combine",
    "connectivity_changes",
    "deduplicate",
    "display",
    "embed",
    "enantiomer",
    "examples",
    "from_geometry",
    "from_json",
    "from_reaction_smiles",
    "from_smiles",
    "geometry_mismatches",
    "invert",
    "is_chiral",
    "is_determined",
    "isomers",
    "isomorphism",
    "low_t",
    "neighbors",
    "products",
    "reactants",
    "reacting_core",
    "reaction_graph",
    "relabel",
    "remove_stereo",
    "reverse",
    "rings",
    "rotors",
    "saddle_point_mismatches",
    "site",
    "split",
    "stereo_at",
    "stereoisomers",
    "symmetry_number",
    "to_json",
    "transition_state",
    "ts_graphs",
    "umbrellas",
    "with_measured_parities",
    "with_parities",
    "with_stereo",
    "without_stereo",
]

# Public names report `protomol` as their module, so tracebacks and reprs show
# `protomol.GraphError`, not the private module that defines it. A class's own
# methods follow it: pytest's doctest finder skips a method whose module isn't its
# class's, and `tests/test_init.py` checks that it finds every example.
for _name in __all__:
    _obj = globals()[_name]
    if callable(_obj):
        _obj.__module__ = __name__
    for _member in vars(_obj).values() if isinstance(_obj, type) else ():
        _function = getattr(_member, "__func__", _member)
        if isinstance(_function, FunctionType):
            _function.__module__ = __name__
del FunctionType, _name, _obj, _member, _function
