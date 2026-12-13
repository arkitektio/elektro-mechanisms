"""The definition hash: what the dynamics are, not how they are described."""

import hashlib
import json
from typing import Any

from .definition import MechanismDefinition

#: Lists whose order means nothing; sorted by `name` (or `variable`) before hashing.
_UNORDERED = {
    "parameters",
    "constants",
    "ions",
    "states",
    "time_derivatives",
    "derived",
    "conditional",
    "kinetic_schemes",
    "exposures",
    "currents",
}


def _strip(value: Any, key: str | None = None) -> Any:
    if isinstance(value, dict):
        return {k: _strip(v, k) for k, v in sorted(value.items()) if k != "description"}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    if isinstance(value, list):
        items = [_strip(v) for v in value]  # pyright: ignore[reportUnknownVariableType]
        if key in _UNORDERED:
            items.sort(key=lambda x: json.dumps(x, sort_keys=True))  # pyright: ignore[reportUnknownLambdaType]
        return items
    return value


def canonical_json(defn: MechanismDefinition) -> str:
    return json.dumps(
        _strip(defn.model_dump(mode="json")), sort_keys=True, separators=(",", ":")
    )


def definition_hash(defn: MechanismDefinition) -> str:
    """sha256 over the canonical form; descriptions and declaration order do not count."""
    return hashlib.sha256(canonical_json(defn).encode()).hexdigest()
