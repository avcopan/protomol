"""The base of the public pydantic models, and the error their constructors raise.

The graph types, `Fragment`, the LS, `StereoChange`, `Rotor` and `Umbrella` derive from
`_Model`, so a call to any of them raises `GraphError` with only pydantic's messages.
Assigning to a field of a frozen model still raises pydantic's `ValidationError`.
"""

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError


class GraphError(ValueError):
    """Invalid graph input (stereomol's GraphError).

    Raised for invalid input by `from_json` and the constructors of the graphs,
    `Fragment`, the LS, `StereoChange`, `Rotor` and `Umbrella`, and for graphs of mixed
    types given to `isomorphism`, `deduplicate` or `combine`.
    """


class _Model(BaseModel):
    """A pydantic model whose constructor raises `GraphError`, not `ValidationError`.

    Only a call to the class goes through this `__init__`. Marked as pydantic's base
    init (as `RootModel` does), so pydantic doesn't route its own validation through
    it, which would revalidate in lax mode and break `from_json`'s strict mode.
    """

    if not TYPE_CHECKING:  # type checkers keep pydantic's signature from the fields

        def __init__(self, /, **data: Any) -> None:  # noqa: ANN401  (as BaseModel)
            try:
                super().__init__(**data)
            except ValidationError as err:
                raise GraphError(_error_messages(err)) from err

        # Private pydantic flag, checked with 2.14.4; test_json.py's "charge-a-string"
        # case fails if strict mode stops holding
        __init__.__pydantic_base_init__ = True


def _error_messages(err: ValidationError) -> str:
    """The messages of pydantic's errors, one per line, without its framing.

    A validator's own error gives its message as it is; any other error (a wrong type,
    a missing field) gives pydantic's message after the field's location.
    """
    lines = []
    for error in err.errors(include_url=False):
        if error["type"] == "value_error":
            lines.append(str(error["ctx"]["error"]))
        else:
            loc = ".".join(map(str, error["loc"]))
            lines.append(f"{loc}: {error['msg']}" if loc else error["msg"])
    return "\n".join(lines)
