"""What a host is shown of the tools: the schemas ``tools/list`` publishes.

``tools/list`` is read by the host at connect time and, in most hosts, placed
in the model's context for the whole session, so its size is a cost every
conversation pays before the first call. The schemas derived from the models
carry a full description on every field; published as they are, the problem
schema alone was repeated once per tool that takes a ``problem``.

This module is the presentation transform applied at that one boundary. It
changes what is *shown*, never what is accepted or returned:

* a description is cut to its first sentence;
* the ``title`` pydantic derives from a property's name is dropped;
* nothing else moves — types, enums, bounds, defaults, ``required`` and
  ``additionalProperties`` are copied as they are, so the published schema
  describes exactly the same documents as the model's own.

The full text stays where it always was: ``OptimizationProblem``'s own JSON
schema, which the ``annealbridge://schema`` resource, ``annealbridge
export-schema`` and ``get_optimization_capabilities`` with ``include_schema:
true`` return untouched. Nothing here is applied to them.

Pure dict-to-dict functions over the standard library: importing this module
needs neither ``mcp`` nor ``anyio``.
"""

import copy
import re
from typing import Any

__all__ = ["first_sentence", "published_input_schema", "published_output_schema"]

# A sentence ends at a full stop followed by whitespace or the end of the
# text. Three kinds of stop are not ends: one closing an abbreviation written
# with inner stops such as "e.g." or "i.e." (a letter, a stop and a letter
# come before it), one closing "etc." or "vs.", and one after a digit (a
# version or a count, as in 'needs "1.3". Each ...'). Every exception errs
# the same way: the cut lands later, so the result is longer, never a
# fragment that stops mid-thought. What follows the stop is not looked at —
# a description's second sentence often opens with a field name in lowercase.
_SENTENCE_END = re.compile(
    r"(?<![A-Za-z]\.[A-Za-z])(?<!\d)(?<!\betc)(?<!\bvs)\.(?=\s|$)"
)

# JSON Schema keywords whose value is a map of name -> schema, a schema, or a
# list of schemas. Every other keyword holds data (a default, an enum, an
# example) and is copied without being read: a default that happens to be an
# object with a "description" key is a value, not a schema.
_SCHEMA_MAPS = frozenset({"properties", "$defs", "patternProperties"})
_SCHEMA_VALUES = frozenset(
    {"items", "additionalProperties", "not", "contains", "propertyNames"}
)
_SCHEMA_LISTS = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})


def first_sentence(text: str) -> str:
    """``text`` with its whitespace collapsed, cut after its first sentence.

    The result is always a prefix of the collapsed text, so it can lose
    detail but never say something the original does not; a text with no
    recognisable sentence end is returned whole.
    """
    collapsed = " ".join(text.split())
    end = _SENTENCE_END.search(collapsed)
    return collapsed if end is None else collapsed[: end.end()]


def published_input_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A tool's input schema as ``tools/list`` publishes it.

    The descriptions of the tool's own parameters are kept whole — they are
    what tells an agent how to call the tool. Those inside ``$defs`` (the
    fields of a model a parameter refers to) are cut to their first sentence.
    """
    return _compact(schema, shorten=False, is_property=False)


def published_output_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A tool's output schema as ``tools/list`` publishes it.

    Every description, the result model's own included, is cut to its first
    sentence. The structure is untouched, so a client validating a result
    against the published schema accepts exactly what it did before.
    """
    return _compact(schema, shorten=True, is_property=False)


def _compact(node: Any, *, shorten: bool, is_property: bool) -> Any:
    """A deep copy of the schema ``node`` with the presentation transform.

    ``shorten`` says whether descriptions at this level are cut; it turns on
    for everything under ``$defs`` and stays on below. ``is_property`` marks
    a schema that sits directly under ``properties``, whose ``title`` is the
    one pydantic generated from the field name.
    """
    if not isinstance(node, dict):
        # ``additionalProperties: false`` and the like.
        return copy.deepcopy(node)
    compact: dict[str, Any] = {}
    for key, value in node.items():
        if key == "title" and is_property and isinstance(value, str):
            continue
        if key == "description" and isinstance(value, str):
            compact[key] = first_sentence(value) if shorten else value
        elif key in _SCHEMA_MAPS and isinstance(value, dict):
            compact[key] = {
                name: _compact(
                    sub,
                    shorten=shorten or key == "$defs",
                    is_property=key != "$defs",
                )
                for name, sub in value.items()
            }
        elif key in _SCHEMA_VALUES:
            compact[key] = _compact(value, shorten=shorten, is_property=False)
        elif key in _SCHEMA_LISTS and isinstance(value, list):
            compact[key] = [
                _compact(sub, shorten=shorten, is_property=False) for sub in value
            ]
        else:
            compact[key] = copy.deepcopy(value)
    return compact
