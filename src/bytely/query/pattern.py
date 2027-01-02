"""Match a pattern someone else wrote, without hanging on it.

Search patterns come from agents. A regular expression such as `(a|aa)+$`
can need exponential time on one line, and Python's `re` cannot be stopped
once a match has started, so a single bad pattern would hang the MCP server
for good. Regular expressions therefore run on the `regex` engine, which
takes a time limit per match. Literal text cannot run away, so it uses `re`,
which is faster.
"""

from __future__ import annotations

import math
import re
import time
from typing import TYPE_CHECKING

import regex

if TYPE_CHECKING:
    from collections.abc import Callable

# The longest one line may take. An ordinary pattern needs well under a
# microsecond a line, so only a runaway one gets near.
LINE_SECONDS = 1.0
# A pattern with none of these means the same as its literal text.
_SPECIAL = frozenset(".^$*+?{}[]\\|()")


class PatternError(ValueError):
    """The pattern is invalid, or too slow; the message says which."""


def line_matcher(
    pattern: str,
    *,
    fixed: bool = False,
    ignore_case: bool = False,
    line_seconds: float = LINE_SECONDS,
    search_seconds: float | None = None,
) -> Callable[[str], bool]:
    """A test for whether a line contains `pattern`.

    The returned function raises `PatternError` once a line takes longer
    than `line_seconds`, or, if `search_seconds` is given, once all lines
    together take longer than that. The two get different messages: a slow
    line is the pattern's fault, a slow search is the amount searched.
    """
    if fixed or _SPECIAL.isdisjoint(pattern):
        literal = re.compile(
            re.escape(pattern), re.IGNORECASE if ignore_case else 0
        )
        return lambda line: literal.search(line) is not None

    try:
        compiled = regex.compile(
            pattern, regex.IGNORECASE if ignore_case else 0
        )
    except regex.error as error:
        raise PatternError(f"Invalid pattern {pattern!r}: {error}") from error
    remaining = math.inf if search_seconds is None else search_seconds

    def matches(line: str) -> bool:
        nonlocal remaining
        timeout = min(line_seconds, remaining)
        started = time.perf_counter()
        try:
            found = compiled.search(line, timeout=timeout)
        except TimeoutError:
            # Shortened to fit the search's limit: the line is not to blame.
            if search_seconds is not None and timeout < line_seconds:
                raise _search_too_slow(pattern, search_seconds) from None
            raise _line_too_slow(pattern, line_seconds) from None
        if search_seconds is not None:
            remaining -= time.perf_counter() - started
            if remaining <= 0:
                raise _search_too_slow(pattern, search_seconds)
        return found is not None

    return matches


def _line_too_slow(pattern: str, seconds: float) -> PatternError:
    return PatternError(
        f"Pattern {pattern!r} took over {_seconds(seconds)} on a single line "
        "and was stopped. Avoid nested or overlapping repeats such as "
        "(a|aa)+, or search for literal text with fixed."
    )


def _search_too_slow(pattern: str, seconds: float) -> PatternError:
    return PatternError(
        f"The search for {pattern!r} was stopped after {_seconds(seconds)}. "
        "No single line was slow: there is too much to search. Narrow it "
        "with `in` (a folder or file), or use a more specific pattern."
    )


def _seconds(seconds: float) -> str:
    return f"{seconds:g} second{'' if seconds == 1 else 's'}"
