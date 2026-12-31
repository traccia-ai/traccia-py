"""{{var}} compile contract (parity with dashboard + Node SDK)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


class CompileError(ValueError):
    """Missing required template variable."""


def extract_variable_names(text: str) -> List[str]:
    seen: Set[str] = set()
    ordered: List[str] = []
    for match in _VAR_RE.finditer(text or ""):
        name = match.group(1)
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def extract_from_body(prompt_type: str, body: Mapping[str, Any]) -> List[str]:
    if prompt_type == "text":
        return extract_variable_names(str(body.get("text") or ""))
    names: List[str] = []
    seen: Set[str] = set()
    for msg in body.get("messages") or []:
        content = msg.get("content") if isinstance(msg, dict) else ""
        for name in extract_variable_names(str(content or "")):
            if name not in seen:
                seen.add(name)
                names.append(name)
    return names


def compile_string(
    template: str,
    variables: Mapping[str, Any],
    *,
    required: Optional[Sequence[str]] = None,
) -> Tuple[str, List[str]]:
    """Substitute {{vars}}. Missing required → CompileError. Unknown extras → warn names."""
    template_vars = extract_variable_names(template)
    req = list(required) if required is not None else []
    req += [n for n in template_vars if n not in req]
    missing = [n for n in req if n not in variables or variables[n] is None]
    if missing:
        raise CompileError(f"Missing required variables: {', '.join(missing)}")

    used = set(template_vars)
    extras = [k for k in variables.keys() if k not in used]

    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        return str(variables[name])

    return _VAR_RE.sub(repl, template), extras


def compile_body(
    prompt_type: str,
    body: Mapping[str, Any],
    variables: Mapping[str, Any],
    *,
    declared: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    if declared:
        required = [d["name"] for d in declared if isinstance(d, dict) and d.get("name")]
    else:
        required = extract_from_body(prompt_type, body)

    # A variable is "used" when the template references it, even if the payload's
    # declared variables list does not mention it. Otherwise a supplied value that
    # was actually substituted would be reported as an unknown extra.
    used = set(required or []) | set(extract_from_body(prompt_type, body))

    if prompt_type == "text":
        text, _ = compile_string(str(body.get("text") or ""), variables, required=required)
        extras = [k for k in variables.keys() if k not in used]
        return {"text": text}, extras

    all_required = list(required)
    all_required += [n for n in extract_from_body(prompt_type, body) if n not in all_required]
    missing = [n for n in all_required if n not in variables or variables[n] is None]
    if missing:
        raise CompileError(f"Missing required variables: {', '.join(missing)}")

    messages_out: List[Dict[str, Any]] = []
    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        content, _ = compile_string(str(msg.get("content") or ""), variables)
        messages_out.append({**msg, "content": content})
    extras = [k for k in variables.keys() if k not in used]
    return {"messages": messages_out}, extras
