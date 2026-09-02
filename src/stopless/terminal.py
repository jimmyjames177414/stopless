"""A ~60-line ANSI helper, so ``uvx stopless`` does not have to install ``rich``.

Colour is disabled automatically when stdout is not a TTY, when ``NO_COLOR`` is set
(https://no-color.org), or when ``--no-color`` is passed. Everything degrades to plain
ASCII, so piping the terminal map into a file gives you the same text without escapes.
"""

from __future__ import annotations

import os
import sys

__all__ = ["Palette", "colour_enabled", "hr"]

_RESET = "\033[0m"
_CODES = {
    "bold": "1",
    "dim": "2",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
    "grey": "90",
}


def colour_enabled(force_off: bool = False, stream: object | None = None) -> bool:
    """Decide whether to emit ANSI escapes."""
    if force_off:
        return False
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    target = stream if stream is not None else sys.stdout
    isatty = getattr(target, "isatty", None)
    return bool(isatty and isatty())


class Palette:
    """Applies (or silently skips) ANSI styling."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, text: str, *styles: str) -> str:
        if not self.enabled or not styles:
            return text
        codes = ";".join(_CODES[s] for s in styles if s in _CODES)
        if not codes:
            return text
        return f"\033[{codes}m{text}{_RESET}"

    def bold(self, text: str) -> str:
        return self._wrap(text, "bold")

    def dim(self, text: str) -> str:
        return self._wrap(text, "dim")

    def red(self, text: str) -> str:
        return self._wrap(text, "red")

    def green(self, text: str) -> str:
        return self._wrap(text, "green")

    def yellow(self, text: str) -> str:
        return self._wrap(text, "yellow")

    def cyan(self, text: str) -> str:
        return self._wrap(text, "cyan")

    def magenta(self, text: str) -> str:
        return self._wrap(text, "magenta")

    def grey(self, text: str) -> str:
        return self._wrap(text, "grey")

    def heading(self, text: str) -> str:
        return self._wrap(text, "bold", "cyan")


def hr(width: int = 74, char: str = "-") -> str:
    return char * width
