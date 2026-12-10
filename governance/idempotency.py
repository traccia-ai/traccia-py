"""Canonical idempotency keys for tool calls.

Keys must match the Node SDK byte for byte: see tests/fixtures/idempotency_vectors.json.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import hashlib
import json
import logging
import math
import re
import types
import unicodedata
import threading
import uuid
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Callable, Dict, Iterator, Literal, Optional, Sequence, Tuple, Union

from traccia.governance.serialization import MAX_DEPTH

KEY_PREFIX = "idk1_"
# A call key or downstream key: the prefix and a SHA-256 or HMAC-SHA256 hex digest. Use fullmatch.
KEY_PATTERN = re.compile(re.escape(KEY_PREFIX) + "[0-9a-f]{64}")

# release/abandon let a retry run (release with a new downstream key); unconfirmed holds the key.
Outcome = Literal["commit", "release", "unconfirmed", "abandon"]
OUTCOME_COMMIT: Outcome = "commit"
OUTCOME_RELEASE: Outcome = "release"
OUTCOME_UNCONFIRMED: Outcome = "unconfirmed"
OUTCOME_ABANDON: Outcome = "abandon"

# How long a call denied as in flight waits and checks again.
DEFAULT_IN_FLIGHT_WAIT_S = 30.0


class Unkeyable(ValueError):
    """The arguments cannot be turned into a stable idempotency key."""


@dataclasses.dataclass(frozen=True)
class IdempotencySpec:
    """An idempotent tool's settings, validated once when the tool is decorated.

    ``defaults`` are already converted by ``key_types``. ``unkeyable``: the dashboard's settings
    do not fit the tool, so every call is unkeyable for this reason.
    """

    name: str
    key_fields: Optional[Tuple[str, ...]] = None
    var_keyword: Optional[str] = None
    scope: str = "agent"
    key_types: Dict[str, str] = dataclasses.field(default_factory=dict)
    defaults: Dict[str, Any] = dataclasses.field(default_factory=dict)
    default_forms: Dict[str, str] = dataclasses.field(default_factory=dict)
    unconfirmed_types: Tuple[type, ...] = ()
    release_types: Tuple[type, ...] = ()
    release_unconfirmed: bool = False
    key_extra: Optional[Callable[..., Any]] = None
    in_flight_wait_s: float = DEFAULT_IN_FLIGHT_WAIT_S
    unkeyable: Optional[str] = None
    key_fields_from_ui: bool = False


_bound: ContextVar[Optional[Union[str, Unkeyable]]] = ContextVar("traccia_idempotency_key", default=None)


def _nfc(s: str, reason: str) -> str:
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        raise Unkeyable(reason) from None
    return unicodedata.normalize("NFC", s)


def _quote(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def _is_numpy_scalar(v: Any) -> bool:
    """A numpy integer, floating or bool scalar, recognised without importing numpy."""
    cls = type(v)
    if cls.__module__ != "numpy" or getattr(v, "ndim", None) != 0:
        return False
    return any(c.__module__ == "numpy" and c.__name__ in ("integer", "floating", "bool_", "bool")
               for c in cls.__mro__)


class _KeyedNone:
    """An explicit None the key keeps as null (see drop_defaults)."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "None"


KEYED_NONE = _KeyedNone()
# What key_types trims: ASCII whitespace only, as Node does (str.strip() and JS trim() strip more).
_KEY_SPACE = " \t\n\r\f\v"
# Decimals (and key_types numbers) whose exponent is beyond this are not keyed as numbers.
_MAX_DECIMAL_EXPONENT = 400


def _enc(v: Any, path: str, depth: int) -> str:
    where = path or "value"
    if v is None or v is KEYED_NONE:
        return "null"
    if _is_numpy_scalar(v):
        v = v.item()  # numpy int, float and bool key like the Python value
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, enum.Enum):
        return _enc(v.value, path, depth)
    if isinstance(v, int):
        try:
            return str(int(v))
        except ValueError:  # beyond sys.get_int_max_str_digits(), 4300 digits by default
            raise Unkeyable(f"{where} is an int too long to write out") from None
    if isinstance(v, float):
        if not math.isfinite(v):
            raise Unkeyable(f"{where} is {v!r}")
        if v.is_integer():
            # The double's exact digits, like JS BigInt(n).toString(), even beyond 2**53.
            return str(int(v))
        text = repr(float(v))  # shortest round-trip digits, the same digits JS picks
        if "e" in text:
            # Python writes 1e-05 where JS writes 0.00001: plain digits on both sides.
            text = format(Decimal(text), "f")
        return text
    if isinstance(v, Decimal):
        # A JSON number in plain digits, trailing zeros stripped: Decimal("10.50") keys as 10.5.
        if not v.is_finite():
            raise Unkeyable(f"{where} is a non-finite Decimal")
        if v == 0:
            return "0"
        if abs(v.adjusted()) > _MAX_DECIMAL_EXPONENT:
            # In plain digits Decimal("1E+200000000") is a 200 MB string, and no JS number holds it.
            raise Unkeyable(f"{where} is a Decimal beyond 1e{_MAX_DECIMAL_EXPONENT}")
        sign, digits, exp = v.as_tuple()  # strip trailing zeros without any decimal context
        while digits[-1] == 0:
            digits, exp = digits[:-1], exp + 1
        return format(Decimal((sign, digits, exp)), "f")
    if isinstance(v, str):
        return _quote(_nfc(v, f"{where} has a lone surrogate"))
    if isinstance(v, datetime):
        if v.utcoffset() is None:
            # No zone marker, so it never equals an aware time (those end in Z).
            return '"%04d-%02d-%02dT%02d:%02d:%02d.%03d"' % (
                v.year, v.month, v.day, v.hour, v.minute, v.second, v.microsecond // 1000)
        try:
            u = v.astimezone(timezone.utc)
        except OverflowError:
            raise Unkeyable(f"{where} is a datetime outside the UTC range") from None
        return '"%04d-%02d-%02dT%02d:%02d:%02d.%03dZ"' % (
            u.year, u.month, u.day, u.hour, u.minute, u.second, u.microsecond // 1000)
    if isinstance(v, date):
        return _quote(v.isoformat())
    if isinstance(v, uuid.UUID):
        return _quote(str(v))
    kind = type(v).__name__
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        names = {f.name for f in dataclasses.fields(v)}
        extra = sorted(k for k in _instance_data(v) if k not in names)
        if extra:
            # Data outside the fields would be left out, so different values could share a key.
            raise Unkeyable(f"{where} is {kind} with attribute '{extra[0]}' that is not a field")
        v = {name: getattr(v, name) for name in (f.name for f in dataclasses.fields(v))}
    elif not isinstance(v, (list, tuple, dict, type)) and callable(getattr(v, "model_dump", None)):
        hidden = [n for n, f in (getattr(type(v), "model_fields", None) or {}).items()
                  if getattr(f, "exclude", None) or getattr(f, "exclude_if", None)]
        hidden += list(getattr(v, "__pydantic_private__", None) or {})
        if hidden:
            raise Unkeyable(f"{where} is {kind} with attribute '{hidden[0]}' that model_dump() leaves out")
        v = v.model_dump(mode="python")
    if not isinstance(v, (list, tuple, dict)):
        raise Unkeyable(f"{where} is {kind}")
    if depth >= MAX_DEPTH:
        raise Unkeyable(f"{where} is nested more than {MAX_DEPTH} levels deep")
    if isinstance(v, dict):
        return _object(v, path, where, depth + 1)
    return "[" + ",".join(_enc(x, f"{path}[{i}]", depth + 1) for i, x in enumerate(v)) + "]"


def _class_attr(cls: type, name: str) -> Any:
    for c in cls.__mro__:
        if name in vars(c):
            return vars(c)[name]
    return None


def _caches_here(attr: Any) -> bool:
    """Whether a class attribute caches its value in the instance ``__dict__`` under its own name
    (functools.cached_property, or a non-data descriptor such as django's cached_property)."""
    if isinstance(attr, functools.cached_property):
        return True
    if attr is None or isinstance(attr, (types.FunctionType, classmethod, staticmethod, property)):
        return False
    kind = type(attr)
    return hasattr(kind, "__get__") and not hasattr(kind, "__set__") and not hasattr(kind, "__delete__")


def _instance_data(v: Any) -> list:
    """The attributes a dataclass instance holds: its ``__dict__`` entries, less cached properties
    (present only once read), plus the ``__slots__`` it fills."""
    cls = type(v)
    try:
        held = [k for k in vars(v) if not _caches_here(_class_attr(cls, k))]
    except TypeError:  # no __dict__
        held = []
    for c in cls.__mro__:
        slots = vars(c).get("__slots__", ())
        for slot in (slots,) if isinstance(slots, str) else slots:
            if slot.startswith("__") and not slot.endswith("__"):
                slot = "_" + c.__name__.lstrip("_") + slot  # a private name, as Python stores it
            if slot not in ("__dict__", "__weakref__") and slot not in held and hasattr(v, slot):
                held.append(slot)
    return held


def _object(d: Dict[Any, Any], path: str, where: str, depth: int) -> str:
    items: Dict[str, Any] = {}
    for k, val in d.items():
        if not isinstance(k, str):
            raise Unkeyable(f"{where} has a {type(k).__name__} key")
        key = _nfc(k, f"{where} has a key with a lone surrogate")
        if key in items:
            raise Unkeyable(f"{where} has two keys that are equal after NFC normalization")
        items[key] = val
    return "{" + ",".join(
        _quote(k) + ":" + _enc(items[k], f"{path}.{k}" if path else k, depth) for k in sorted(items)
    ) + "}"


def canonical_json(value: Any) -> str:
    """Canonical JSON for ``value``; raises ``Unkeyable`` if it has no stable form."""
    return _enc(value, "", 0)


KEY_TYPES = ("string", "number", "boolean")
_PLAIN_NUMBER = re.compile(r"-?[0-9]+(\.[0-9]+)?")


def _coerce(value: Any, kind: str) -> Any:
    if _is_numpy_scalar(value):
        value = value.item()  # np.int64(123) converts like 123
    if kind == "string" and isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
        try:
            return _enc(value, "", 0)  # its canonical number text: 123 -> "123", 10.0 -> "10"
        except ValueError:  # Unkeyable: left as given, so the key says why
            return value
    if kind in ("number", "boolean") and isinstance(value, str):
        text = value.strip(_KEY_SPACE)
        if kind == "number" and _PLAIN_NUMBER.fullmatch(text):
            number = Decimal(text)  # "007.50" -> 7.5; beyond the bound it stays text
            return number if number == 0 or abs(number.adjusted()) <= _MAX_DECIMAL_EXPONENT else value
        if kind == "boolean" and text.lower() in ("true", "false"):
            return text.lower() == "true"
    return value


def coerce_key_types(arguments: Dict[str, Any], key_types: Optional[Dict[str, str]]) -> Dict[str, Any]:
    """``arguments`` with the named fields converted to their declared type, for the key only, so
    123 and "123" key the same. A value that does not convert is left as it is."""
    if not key_types:
        return arguments
    out = dict(arguments)
    for name, kind in key_types.items():
        if name in out:
            out[name] = _coerce(out[name], kind)
    return out


# Defaults whose canonical form can never change. A tuple of them is one too.
_FIXED_TYPES = (type(None), bool, int, float, str, Decimal, uuid.UUID, date)


def _fixed(value: Any) -> bool:
    kind = type(value)
    if kind is tuple:
        return all(type(v) in _FIXED_TYPES for v in value)
    if kind is datetime:
        return value.tzinfo is None or type(value.tzinfo) is timezone
    return kind in _FIXED_TYPES


def fixed_default_forms(defaults: Dict[str, Any]) -> Dict[str, str]:
    """The canonical form of each immutable default, read once at decoration; drop_defaults()
    canonicalises any other default on every call."""
    forms = {}
    for name, value in defaults.items():
        if _fixed(value):
            try:
                forms[name] = canonical_json(value)
            except Exception:  # noqa: BLE001 - not keyable: compared on every call
                pass
    return forms


def drop_defaults(
    arguments: Dict[str, Any], defaults: Dict[str, Any], forms: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """``arguments`` with those left at their default (the same object or canonical form) set to
    None, so they key as if omitted, as in Node. An explicit None for a non-None default keys as null.
    """
    def at_default(name: str) -> bool:
        if name not in defaults:
            return False
        value, default = arguments[name], defaults[name]
        if value is default:
            return True
        try:
            form = canonical_json(value)
            return form == (forms[name] if forms and name in forms else canonical_json(default))
        except Exception:  # unkeyable on either side: keep it, and let derive_key say why
            return False

    # None rather than removed: a key field left at its default still counts as given.
    def keyed(name: str, value: Any) -> Any:
        if at_default(name):
            return None
        if value is None and name in defaults and defaults[name] is not None:
            return KEYED_NONE
        return value

    return {k: keyed(k, v) for k, v in arguments.items()}


_logger = logging.getLogger(__name__)
_warned_missing: set = set()


def _warn_missing_once(tool: str, name: str) -> None:
    if (tool, name) in _warned_missing:
        return
    _warned_missing.add((tool, name))
    _logger.warning(
        "idempotent tool %r: key_fields names %r, which this call does not have, so it is left out "
        "of the key; write '%s?' if it may be left out, or fix the name", tool, name, name)


# --- settings from the dashboard ------------------------------------------------------------------

# The dashboard settings read; any other key a newer server sends is ignored.
_UI_FIELDS = ("key_fields", "scope", "release_unconfirmed", "key_types")
_warned_ui: set = set()
_ui_lock = threading.Lock()
# func -> {(id(code spec), tool name, frozen settings): (code spec, effective spec)}
_ui_specs: "weakref.WeakKeyDictionary[Callable[..., Any], Dict[Tuple[int, str, str], Tuple[Optional[IdempotencySpec], IdempotencySpec]]]" = (
    weakref.WeakKeyDictionary())


def ui_settings(tools: Dict[str, Dict[str, Any]], name: str) -> Optional[Dict[str, Any]]:
    """The dashboard's settings for tool ``name`` (matched trimmed, ignoring case), or None."""
    if name in tools:
        return tools[name]
    wanted = name.strip().lower()
    for listed, settings in tools.items():
        if listed.strip().lower() == wanted:
            return settings
    return None


def _warn_ui_once(once: Tuple[str, str], message: str, *args: Any) -> None:
    """Log ``message`` the first time ``once`` (the tool and what is wrong) is seen."""
    with _ui_lock:
        if once in _warned_ui:
            return
        _warned_ui.add(once)
    _logger.warning(message, *args)


def _build_from_ui(code: Optional[IdempotencySpec], ui: Dict[str, Any], func: Callable[..., Any], name: str) -> IdempotencySpec:
    """The code spec with each field the dashboard set overriding it; code-only options are kept.
    Settings the tool cannot take make every call unkeyable."""
    # Imported here: the validator's module imports this one while it loads.
    from traccia.instrumentation.decorator import _build_idempotency_spec

    tool = code.name if code is not None else name
    ui = dict(ui)
    if ui.get("key_fields") == []:
        # "No fields" would key nothing: read it as not set.
        del ui["key_fields"]
    if ui.get("release_unconfirmed") is not None and not isinstance(ui["release_unconfirmed"], bool):
        _warn_ui_once((tool, "release_unconfirmed type"),
                      "idempotent tool %r: the dashboard's release_unconfirmed is %r, not true or false; "
                      "it is ignored", tool, ui["release_unconfirmed"])
        del ui["release_unconfirmed"]

    def given(field: str, code_value: Any) -> Any:
        value = ui.get(field)
        return code_value if value is None else value

    release_unconfirmed = given("release_unconfirmed", code.release_unconfirmed if code else False)
    unconfirmed_on = code.unconfirmed_types if code is not None else ()
    if unconfirmed_on and release_unconfirmed and ui.get("release_unconfirmed") is not None:
        # The dashboard wins: a retry runs after an unclear failure, so nothing is held.
        _warn_ui_once((tool, "unconfirmed_on ignored"),
                      "idempotent tool %r: the dashboard lets a retry run after an unclear failure, "
                      "so its unconfirmed_on is ignored", tool)
        unconfirmed_on = ()
    try:
        spec = _build_idempotency_spec(
            func,
            name=tool,
            as_type="tool",
            idempotent=True,
            key_fields=given("key_fields", code.key_fields if code else None),
            unconfirmed_on=unconfirmed_on or None,
            release_on=(code.release_types or None) if code is not None else None,
            release_unconfirmed=release_unconfirmed,
            idempotency_scope=given("scope", code.scope if code else None),
            key_extra=code.key_extra if code is not None else None,
            in_flight_wait_s=code.in_flight_wait_s if code is not None else None,
            key_types=given("key_types", code.key_types if code else None),
        )
    except (TypeError, ValueError) as exc:
        reason = f"dashboard idempotency settings: {exc}"
        _warn_ui_once((tool, reason), "idempotent tool %r: %s; its calls cannot be keyed until the "
                                      "settings or the tool change", tool, reason)
        scope = ui.get("scope") if ui.get("scope") in ("agent", "workspace") else (code.scope if code else "agent")
        base = code if code is not None else IdempotencySpec(name=tool)
        return dataclasses.replace(base, scope=scope, unkeyable=reason)
    # A signature with **kwargs cannot rule out a field, so each call is checked (missing_ui_key_field()).
    return dataclasses.replace(spec, key_fields_from_ui=True) if ui.get("key_fields") is not None else spec


def missing_ui_key_field(spec: IdempotencySpec, arguments: Dict[str, Any]) -> Optional[Unkeyable]:
    """Unkeyable when the dashboard named a required key field this call lacks (a typo would
    otherwise key different calls alike), else None. Key fields set in code are not checked here."""
    if not spec.key_fields_from_ui or not spec.key_fields:
        return None
    for field in spec.key_fields:
        if field.endswith("?") or field in arguments:
            continue
        reason = f"dashboard idempotency settings: key field '{field}' is not in this call"
        _warn_ui_once((spec.name, reason), "idempotent tool %r: %s; its calls cannot be keyed until the "
                                           "settings or the tool change", spec.name, reason)
        return Unkeyable(reason)
    return None


def effective_spec(
    code: Optional[IdempotencySpec], ui: Optional[Dict[str, Any]], func: Callable[..., Any], name: str
) -> Tuple[Optional[IdempotencySpec], str]:
    """The spec a tool call uses and its source: ``"ui"`` when the dashboard lists the tool, else
    ``"code"``. Cached per function, name and settings (one function can be several tools)."""
    if ui is None:
        return code, "code"
    frozen = json.dumps({k: ui[k] for k in _UI_FIELDS if k in ui}, sort_keys=True, default=str)
    cache_key = (id(code), name, frozen)
    with _ui_lock:
        try:
            per_func = _ui_specs.setdefault(func, {})
        except TypeError:  # cannot be weakly referenced: build every call
            per_func = {}
        hit = per_func.get(cache_key)
    if hit is not None and hit[0] is code:
        return hit[1], "ui"
    spec = _build_from_ui(code, ui, func, name)
    with _ui_lock:
        per_func[cache_key] = (code, spec)
    return spec, "ui"


def derive_key(agent_id: Optional[str], tool: str, arguments: Dict[str, Any],
               key_fields: Optional[Sequence[str]] = None, extra: Any = None) -> str:
    """``idk1_`` + SHA-256 of the canonical call; ``None`` arguments are dropped.

    Same bytes as ``canonical_json({"agent", "args", "tool", "v": 1})``, built here so reasons
    name argument paths. ``extra`` (from ``key_extra``) adds an ``"extra"`` member unless None.
    """
    if key_fields is None:
        names = list(arguments)
    else:
        names = []
        for field in key_fields:
            name, optional = (field[:-1], True) if field.endswith("?") else (field, False)
            if name in arguments:
                names.append(name)
            elif not optional:
                _warn_missing_once(tool, name)  # left out, like 'cc?'; likely a typo
    args = {k: arguments[k] for k in names if arguments[k] is not None}
    agent = _enc("" if agent_id is None else agent_id, "agent", 1)
    extra_member = "" if extra is None else ',"extra":' + _enc(extra, "key_extra", 1)
    material = '{"agent":%s,"args":%s%s,"tool":%s,"v":1}' % (
        agent, _enc(args, "", 1), extra_member, _enc(tool, "tool", 1))
    return KEY_PREFIX + hashlib.sha256(material.encode("utf-8")).hexdigest()


class DefiniteFailure(Exception):
    """Raise from an idempotent tool to say its call surely did not happen, so the key is freed
    and a retry runs: ``raise traccia.DefiniteFailure("card declined") from err``. It vouches for
    everything below it in the chain."""


# How many chained errors is_unconfirmed() reads; a walk cut short holds the call.
_WALK_BUDGET = 1000


def _attr(obj: object, name: str) -> object:
    """``getattr`` that never raises."""
    try:
        return getattr(obj, name, None)
    except Exception:  # noqa: BLE001
        return None


def _chained(error: BaseException) -> list:
    """``error``'s cause, context (also behind ``from None``) and exception group members."""
    linked = [_attr(error, "__cause__"), _attr(error, "__context__")]
    if any(c.__name__ == "BaseExceptionGroup" for c in type(error).__mro__):
        members = _attr(error, "exceptions")
        if isinstance(members, (tuple, list)):
            linked.extend(members)
    return linked


def is_unconfirmed(exc: BaseException, unconfirmed_on: Sequence[type] = (),
                   release_on: Sequence[type] = ()) -> bool:
    """Whether a tool call that raised ``exc`` may have done its side effect, so its key is held.

    Not held only for a ``DefiniteFailure`` or ``release_on`` type with no ``unconfirmed_on`` type
    anywhere in its chain: an error describes only the last request. A group is judged as itself.
    """
    if not isinstance(exc, (DefiniteFailure, *release_on)):
        return True
    hold_types = tuple(unconfirmed_on)
    if not hold_types:
        return False
    stack: list = [exc]
    seen: set = set()
    while stack:
        current = stack.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        if len(seen) >= _WALK_BUDGET:
            return True  # errors still unread: one of them may be an unconfirmed_on type
        seen.add(id(current))
        if isinstance(current, hold_types):
            return True
        stack.extend(_chained(current))
    return False


def idempotency_key() -> str:
    """The key of the idempotent tool call running now."""
    value = _bound.get()
    if value is None:
        raise RuntimeError("idempotency_key() called outside an idempotent tool")
    if isinstance(value, Unkeyable):
        raise value.with_traceback(None)
    return value


@contextmanager
def bound_key(value: Optional[Union[str, Unkeyable]]) -> Iterator[None]:
    """Make ``idempotency_key()`` return ``value`` (or raise it) inside the block; None changes nothing."""
    if value is None:
        yield
        return
    token = _bound.set(value)
    try:
        yield
    finally:
        _bound.reset(token)
