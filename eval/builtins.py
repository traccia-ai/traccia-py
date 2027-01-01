"""Local ports of platform deterministic scorers."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Any, Callable, Dict, Optional, Set, Tuple

BUILTIN_SCORERS = frozenset({"exact_match", "contains", "json_valid"})


def builtin_definition_hash(name: str) -> str:
    payload = '{"implementation_version":"1","type":"' + name + '"}'
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _json_key(key: Any) -> str:
    """Convert a dictionary key to a string using the rules of the json module."""
    if isinstance(key, str):
        return key
    if isinstance(key, bool):
        return "true" if key else "false"
    if key is None:
        return "null"
    if isinstance(key, int):
        return int.__repr__(key)
    if isinstance(key, float):
        return json.dumps(float(key))
    return str(key)


def _stringify_dict_keys(value: Any, seen: Optional[Set[int]] = None) -> Any:
    """Recursively copy containers, converting dictionary keys to JSON strings."""
    if not isinstance(value, (dict, list, tuple)):
        return value
    if seen is None:
        seen = set()
    ident = id(value)
    if ident in seen:
        raise ValueError("Circular reference detected")
    seen.add(ident)
    try:
        if isinstance(value, dict):
            return {
                _json_key(key): _stringify_dict_keys(item, seen)
                for key, item in value.items()
            }
        return [_stringify_dict_keys(item, seen) for item in value]
    finally:
        seen.remove(ident)


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (dict, list)):
        try:
            return json.dumps(value, sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError):
            # Values such as datetimes, or dicts with non-string keys, are not JSON
            # serializable. Fall back to default=str so scoring compares them instead of raising.
            try:
                return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                # Mixed-type keys cannot be sorted directly. Stringify them first so
                # equivalent dictionaries produce the same text regardless of order.
                try:
                    return json.dumps(
                        _stringify_dict_keys(value),
                        sort_keys=True,
                        ensure_ascii=False,
                        default=str,
                    )
                except (TypeError, ValueError):
                    return str(value).strip()
    return str(value).strip()


# Characters models often write where a test author types the ASCII one. They look the same
# but don't compare equal: "don\u2019t" vs "don't", "\u201cyes\u201d" vs '"yes"'.
_QUOTE_LOOKALIKES = str.maketrans(
    {
        "\u2018": "'",  # left single quotation mark
        "\u2019": "'",  # right single quotation mark (curly apostrophe)
        "\u201a": "'",  # single low-9 quotation mark
        "\u201b": "'",  # single high-reversed-9 quotation mark
        "\u2032": "'",  # prime
        "\u2035": "'",  # reversed prime
        "\u201c": '"',  # left double quotation mark
        "\u201d": '"',  # right double quotation mark
        "\u201e": '"',  # double low-9 quotation mark
        "\u201f": '"',  # double high-reversed-9 quotation mark
        "\u2033": '"',  # double prime
        "\u2036": '"',  # reversed double prime
    }
)


def _fold_unicode(text: str) -> str:
    """Make text that only differs in look-alike characters compare equal.

    Curly quotes and primes are mapped to ASCII quotes first. Then NFKC turns
    compatibility characters into their plain form: no-break, narrow no-break and other
    fixed-width spaces become a normal space, full-width letters become ASCII, and
    ligatures are split. The order matters: NFKC splits a double prime (U+2033) into
    two single primes, so mapping after it would turn ``6\u2033`` into ``6''``
    instead of ``6"``.
    """
    return unicodedata.normalize("NFKC", text.translate(_QUOTE_LOOKALIKES))


def _prepare_pair(
    output: Any, expected: Any, config: Optional[Dict[str, Any]]
) -> Tuple[str, str]:
    """Normalize output and expected the same way for the text-matching scorers.

    ``config`` keys:
      - ``case_sensitive`` (default False): compare case as written.
      - ``normalize_unicode`` (default False): fold look-alike characters first
        (see :func:`_fold_unicode`).
    """
    cfg = config or {}
    a = _normalize_text(output)
    e = _normalize_text(expected)
    if cfg.get("normalize_unicode", False):
        a, e = _fold_unicode(a), _fold_unicode(e)
    if not cfg.get("case_sensitive", False):
        a, e = a.lower(), e.lower()
    return a, e


def score_exact_match(*, output: Any, expected: Any, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if expected is None:
        return {"name": "exact_match", "passed": False, "reason": "missing_expected_output", "score": 0.0}
    a, e = _prepare_pair(output, expected, config)
    passed = a == e
    return {
        "name": "exact_match",
        "passed": passed,
        "reason": None if passed else "mismatch",
        "score": 1.0 if passed else 0.0,
    }


def score_contains(*, output: Any, expected: Any, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if expected is None:
        return {"name": "contains", "passed": False, "reason": "missing_expected_output", "score": 0.0}
    a, e = _prepare_pair(output, expected, config)
    if not e:
        return {"name": "contains", "passed": False, "reason": "empty_expected", "score": 0.0}
    passed = e in a
    return {
        "name": "contains",
        "passed": passed,
        "reason": None if passed else "not_found",
        "score": 1.0 if passed else 0.0,
    }


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


def score_json_valid(*, output: Any, expected: Any = None, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    _ = expected, config
    if isinstance(output, (dict, list)):
        try:
            json.dumps(output, allow_nan=False)
        except (TypeError, ValueError):
            return {"name": "json_valid", "passed": False, "reason": "not_json", "score": 0.0}
        return {"name": "json_valid", "passed": True, "reason": None, "score": 1.0}
    if not isinstance(output, str):
        return {"name": "json_valid", "passed": False, "reason": "not_json", "score": 0.0}
    text = output.strip()
    if not text:
        return {"name": "json_valid", "passed": False, "reason": "empty", "score": 0.0}
    try:
        parsed = json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError):
        return {"name": "json_valid", "passed": False, "reason": "parse_error", "score": 0.0}
    if not isinstance(parsed, (dict, list)):
        return {"name": "json_valid", "passed": False, "reason": "not_object_or_array", "score": 0.0}
    return {"name": "json_valid", "passed": True, "reason": None, "score": 1.0}


_BUILTIN_IMPL: Dict[str, Callable[..., Dict[str, Any]]] = {
    "exact_match": score_exact_match,
    "contains": score_contains,
    "json_valid": score_json_valid,
}


def run_builtin_scorer(
    name: str,
    *,
    output: Any,
    expected: Any = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    impl = _BUILTIN_IMPL.get(name)
    if not impl:
        raise ValueError(f"Unknown builtin scorer: {name}")
    out = impl(output=output, expected=expected, config=config)
    out.setdefault("name", name)
    out.setdefault("status", "judged")
    out["type"] = name
    out["scorer_name"] = name
    out.setdefault("definition_hash", builtin_definition_hash(name))
    out.setdefault("definition_identity", "builtin")
    return out
