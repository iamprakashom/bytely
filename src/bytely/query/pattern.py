"""Match a pattern someone else wrote, without hanging on it.

Search patterns come from agents. A regular expression such as `(a|aa)+$`
can need exponential time on one line, and Python's `re` cannot be stopped
once a match has started, so a single bad pattern would hang the MCP server
for good. Regular expressions therefore run on the `regex` engine, which
takes a time limit per match. Literal text cannot run away, so it uses `re`,
which is faster.
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING

import regex

if TYPE_CHECKING:
    from collections.abc import Callable

# The longest one line may take, and all lines together. An ordinary pattern
# needs well under a microsecond a line, so only a runaway one gets near.
LINE_SECONDS = 1.0
SEARCH_SECONDS = 30.0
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
    search_seconds: float = SEARCH_SECONDS,
) -> Callable[[str], bool]:
    """A test for whether a line contains `pattern`.

    The returned function raises `PatternError` once a line takes longer
    than `line_seconds`, or all lines together longer than `search_seconds`.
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
    remaining = search_seconds

    def matches(line: str) -> bool:
        nonlocal remaining
        started = time.perf_counter()
        try:
            found = compiled.search(line, timeout=min(line_seconds, remaining))
        except TimeoutError:
            raise _too_slow(pattern) from None
        remaining -= time.perf_counter() - started
        if remaining <= 0:
            raise _too_slow(pattern)
        return found is not None

    return matches


def _too_slow(pattern: str) -> PatternError:
    return PatternError(
        f"Pattern {pattern!r} is too slow and was stopped. Avoid nested or "
        "overlapping repeats such as (a|aa)+, or search for literal text "
        "with fixed."
    )
