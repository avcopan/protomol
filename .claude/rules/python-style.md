# Python code style

This file comes from the copier template and is updated by `pixi run copier-update`.

These conventions go beyond what Ruff and ty enforce.
Follow them when writing or reviewing Python code here.
To settle a new one, agree on it with the user, then add it to this file in the copier-pixi-python template, so that every project gets it.

## Imports

Import from inside the package with relative imports (`from .codec import Codec`, `from ..native import NativeOutput`).
Tests, which are outside the package, use absolute ones.

## Item order in a module

Put the most important code first, so the file reads top-down:

1. The module docstring, imports, and `__all__`
2. Type aliases and constants that signatures need (`FloatArray`, `Dim`)
3. The module's main public class
4. Public functions built on the main class
5. Supporting public classes
6. The exception classes
7. Private helpers (`_name`), functions and classes alike

Tests live in `tests/`, not in the module.

Python runs a module top to bottom, so anything needed while the module is imported must come before its use: base classes (`class Len(Shape)` follows `Shape`), decorators, default arguments, and type annotations (Python 3.13 and older evaluate annotations when the function is defined).
A name used only inside a function or method body can come later, which is what lets the exceptions and private helpers sit at the bottom.
A `type Dim = ...` statement (Python 3.12+) is evaluated lazily, so an alias written that way can be used in annotations above it.

## Item order in a class body

1. Fields and `model_config` (pydantic models, dataclasses), then validators
2. Constructors: `__init__`, then `@classmethod` constructors (`from_*`, `with_*`)
3. Mutators (`add_*`, `remove_*`, `set_*`)
4. Accessors, which read stored data directly
5. Derived properties, computed from the whole value
6. Algorithms, which search or traverse and return a structure
7. Dunder protocol methods (`__repr__`, `__eq__`, `__len__`, `__get_pydantic_core_schema__`)
8. Private methods (`_name`)

The groups are named by how a method relates to the stored data, not by topic, so a new method has one place to go.
Dunder methods other than `__init__` come after the public methods, the way Rust puts trait impls after a type's own methods: they say how the class plugs into Python, not what it does.
In a long class body, head each group with a plain `# Constructors`-style comment.

Example: `Shape` in ktdata's `types.py` is `__init__`, `match`, `__repr__`, `__get_pydantic_core_schema__`, `_check`, `_array_schema`.
