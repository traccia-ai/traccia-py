"""asyncio and CPython internals a governed tool reads, which have no public API: whether a
cancelled task's coroutine ever ran, and a future's error without marking it retrieved."""

from __future__ import annotations

import dis
import functools
import inspect
import types
from typing import Any, Optional


def unstarted_task_frame(task: Any) -> Any:
    """The frame of a task's coroutine that has not taken its first step yet, else None."""
    try:
        get_coro = getattr(task, "get_coro", None)
        coro = get_coro() if callable(get_coro) else None
        # Native coroutines only: a compiled Coroutine has no cr_frame.
        if not isinstance(coro, types.CoroutineType) or inspect.getcoroutinestate(coro) != inspect.CORO_CREATED:
            return None  # already running (an eager task), or not a native coroutine: not known
        return coro.cr_frame
    except Exception:  # noqa: BLE001 - not known: a cancel then counts as unconfirmed
        return None


def never_ran(frame: Any) -> bool:
    """Whether a coroutine frame never got past the RESUME that opens its body (or, 3.14+, the
    instruction after it). Before 3.11 (no RESUME) it counts as having run."""
    entry = _entry_offset(frame.f_code)
    return entry is not None and frame.f_lasti <= entry


@functools.lru_cache(maxsize=256)
def _entry_offset(code: Any) -> Optional[int]:
    """The offset of the instruction after the first RESUME, or None without one."""
    instructions = iter(dis.get_instructions(code))
    for instruction in instructions:
        if instruction.opname == "RESUME":
            following = next(instructions, None)
            return instruction.offset if following is None else following.offset
    return None


def peek_exception(future: Any) -> Optional[BaseException]:
    """A finished, not cancelled future's error, without marking it retrieved (asyncio still logs it)."""
    return getattr(future, "_exception", None)
