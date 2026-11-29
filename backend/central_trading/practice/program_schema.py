"""JSON schema for asking an LLM to produce a practice ``Program``.

Used by the compiler (instructions -> program) and by strategy chat
(program + change request -> new program). Structured-output schemas need
every property required and ``additionalProperties: false``, so optional
values are nullable instead of omitted. ``program_from_llm`` turns the
model's JSON back into a validated ``Program`` and drops nulls.
"""

from __future__ import annotations

from typing import get_args

from .program import Exit, Program, Size, Trigger


def _enum(model, field: str) -> list[str]:
    return list(get_args(model.model_fields[field].annotation))


_NULLABLE_NUM = {"anyOf": [{"type": "number"}, {"type": "null"}]}
_NULLABLE_INT = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
_NULLABLE_STR = {"anyOf": [{"type": "string"}, {"type": "null"}]}


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_TRIGGER = _obj({"type": {"type": "string", "enum": _enum(Trigger, "type")}, "value": _NULLABLE_NUM,
                 "window": _NULLABLE_INT, "date": _NULLABLE_STR})
_EXIT = _obj({"type": {"type": "string", "enum": _enum(Exit, "type")}, "value": _NULLABLE_NUM,
              "window": _NULLABLE_INT, "date": _NULLABLE_STR,
              "sensitivity": {"anyOf": [{"type": "string", "enum": ["tight", "normal", "loose"]}, {"type": "null"}]}})
_LEG = _obj({
    "symbol": {"type": "string"},
    "size": _obj({"type": {"type": "string", "enum": _enum(Size, "type")}, "value": {"type": "number"}}),
    "entry": {"type": "array", "items": _TRIGGER},
    "exits": {"type": "array", "items": _EXIT},
    "repeat": {"type": "boolean"},
})
PROGRAM_JSON_SCHEMA = _obj({
    "legs": {"type": "array", "items": _LEG},
    "readback": {"type": "array", "items": {"type": "string"}},
    "unsupported": {"type": "array", "items": {"type": "string"}},
    "assumptions": {"type": "array", "items": {"type": "string"}},
})


def _strip_nulls(value):
    if isinstance(value, dict):
        return {k: _strip_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_strip_nulls(v) for v in value]
    return value


def program_from_llm(raw: dict, asset_class: str) -> Program:
    """Validate the model's output. Raises pydantic.ValidationError if it doesn't fit the language."""
    data = _strip_nulls(raw)
    data["asset_class"] = asset_class
    return Program.model_validate(data)
