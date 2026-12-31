"""Scorers turn a model response into a number in ``[0, 1]``.

v0.1 ships six deterministic scorers and **no LLM judge**. That is a deliberate omission,
not an oversight: a judge model is itself sensitive to the words being ablated, so a judged
ablation experiment measures the judge and the subject at the same time and cannot separate
them. Adding one properly needs its own control arm, and that is on the "not built yet" list.

Every scorer is versioned (``exact_match:v1``). The version goes into the manifest and into
every ``Outcome``, so re-scoring an old run with a changed scorer is visible rather than
silent.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

__all__ = [
    "SCORERS",
    "ScoreResult",
    "Scorer",
    "ScorerError",
    "available_scorers",
    "build_scorer",
]


class ScorerError(ValueError):
    """The scorer could not be built or could not run."""


@dataclass(frozen=True)
class ScoreResult:
    score: float
    passed: bool
    detail: dict[str, Any]


class Scorer(Protocol):
    @property
    def name(self) -> str:
        """Versioned scorer name, written into every Outcome."""

    def __call__(self, response: str, expected: str) -> ScoreResult:
        """Score one response."""


def _binary(passed: bool, detail: dict[str, Any]) -> ScoreResult:
    return ScoreResult(score=1.0 if passed else 0.0, passed=passed, detail=detail)


@dataclass(frozen=True)
class ExactMatch:
    """Whitespace-stripped string equality. Case-sensitive on purpose.

    Case matters more than it looks: "Yes." and "yes" are the same answer to a human and a
    different answer to a downstream parser, and instruction ablation frequently changes
    exactly that. Use ``contains`` if you do not care.
    """

    @property
    def name(self) -> str:
        return "exact_match:v1"

    def __call__(self, response: str, expected: str) -> ScoreResult:
        got = response.strip()
        want = expected.strip()
        return _binary(got == want, {"expected": want, "got": got})


@dataclass(frozen=True)
class Contains:
    """Case-insensitive substring test."""

    @property
    def name(self) -> str:
        return "contains:v1"

    def __call__(self, response: str, expected: str) -> ScoreResult:
        got = response.strip()
        want = expected.strip()
        return _binary(want.casefold() in got.casefold(), {"expected": want, "got": got})


@dataclass(frozen=True)
class NumericTolerance:
    """First number in the response, compared to ``expected`` within a tolerance."""

    tolerance: float = 1e-6
    relative: bool = False

    _NUMBER = re.compile(r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")

    @property
    def name(self) -> str:
        kind = "rel" if self.relative else "abs"
        return f"numeric_tolerance:v1({kind}={self.tolerance:g})"

    def __call__(self, response: str, expected: str) -> ScoreResult:
        try:
            want = float(expected.strip().replace(",", ""))
        except ValueError as exc:
            raise ScorerError(f"expected value {expected!r} is not a number") from exc
        match = self._NUMBER.search(response)
        if not match:
            return _binary(False, {"expected": want, "got": None, "reason": "no number found"})
        got = float(match.group(0).replace(",", ""))
        limit = abs(want) * self.tolerance if self.relative else self.tolerance
        return _binary(abs(got - want) <= limit, {"expected": want, "got": got, "limit": limit})


@dataclass(frozen=True)
class JsonField:
    """Pull a dotted path out of the first JSON object in the response and compare it."""

    path: str

    @property
    def name(self) -> str:
        return f"json_field:v1({self.path})"

    @staticmethod
    def _extract_json(response: str) -> Any:
        text = response.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?|```$", "", text).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None

    def __call__(self, response: str, expected: str) -> ScoreResult:
        document = self._extract_json(response)
        if document is None:
            return _binary(False, {"expected": expected, "got": None, "reason": "no JSON found"})
        cursor: Any = document
        for part in self.path.split("."):
            if isinstance(cursor, dict) and part in cursor:
                cursor = cursor[part]
            elif isinstance(cursor, list) and part.isdigit() and int(part) < len(cursor):
                cursor = cursor[int(part)]
            else:
                return _binary(
                    False,
                    {"expected": expected, "got": None, "reason": f"path {self.path!r} missing"},
                )
        got = json.dumps(cursor) if isinstance(cursor, (dict, list)) else str(cursor)
        return _binary(got.strip() == expected.strip(), {"expected": expected, "got": got})


@dataclass(frozen=True)
class RegexScorer:
    """``expected`` is a regex; the response passes if the pattern is found."""

    @property
    def name(self) -> str:
        return "regex:v1"

    def __call__(self, response: str, expected: str) -> ScoreResult:
        try:
            pattern = re.compile(expected, re.IGNORECASE | re.DOTALL)
        except re.error as exc:
            raise ScorerError(f"expected value {expected!r} is not a valid regex: {exc}") from exc
        match = pattern.search(response)
        return _binary(
            match is not None,
            {
                "pattern": expected,
                "got": response.strip()[:200],
                "match": match.group(0) if match else None,
            },
        )


def split_command(command: str, windows: bool = os.name == "nt") -> list[str]:
    """Split a command as a shell does. On Windows a backslash belongs to a path, and escapes nothing."""
    if not windows:
        return shlex.split(command)
    words = shlex.split(command, posix=False)
    return [w[1:-1] if len(w) > 1 and w[0] == w[-1] and w[0] in "\"'" else w for w in words]


@dataclass(frozen=True)
class ScriptScorer:
    """Run an external command; exit code 0 passes, stdout may override the score.

    **This executes a command you supply on the command line.** It is never read from the
    corpus file, precisely so that sharing a corpus can never cause code execution on
    someone else's machine — see ``SECURITY.md``. The response arrives on stdin and the
    expected value is ``argv[1]``.
    """

    command: str
    timeout: float = 30.0

    @property
    def name(self) -> str:
        return f"script:v1({self.command})"

    def __call__(self, response: str, expected: str) -> ScoreResult:
        argv = [*split_command(self.command), expected]
        try:
            completed = subprocess.run(
                argv,
                input=response,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise ScorerError(f"scorer command not found: {self.command}") from exc
        except subprocess.TimeoutExpired as exc:
            raise ScorerError(f"scorer command timed out after {self.timeout}s") from exc

        passed = completed.returncode == 0
        score = 1.0 if passed else 0.0
        stdout = completed.stdout.strip()
        if stdout:
            # A non-numeric last line just means the command printed a message rather
            # than a score; the exit code still decides pass/fail.
            with contextlib.suppress(ValueError):
                score = max(0.0, min(1.0, float(stdout.splitlines()[-1])))
        return ScoreResult(
            score=score,
            passed=passed,
            detail={
                "exit_code": completed.returncode,
                "stdout": stdout[:200],
                "stderr": completed.stderr.strip()[:200],
            },
        )


SCORERS: dict[str, Callable[..., Scorer]] = {
    "exact_match": ExactMatch,
    "contains": Contains,
    "numeric_tolerance": NumericTolerance,
    "json_field": JsonField,
    "regex": RegexScorer,
    "script": ScriptScorer,
}


def available_scorers() -> list[str]:
    return sorted(SCORERS)


def build_scorer(
    name: str,
    *,
    tolerance: float = 1e-6,
    relative: bool = False,
    json_path: str | None = None,
    script_command: str | None = None,
) -> Scorer:
    """Construct a scorer from CLI arguments, with errors that say what is missing."""
    if name not in SCORERS:
        raise ScorerError(f"unknown scorer {name!r}. Available: {', '.join(available_scorers())}")
    if name == "numeric_tolerance":
        return NumericTolerance(tolerance=tolerance, relative=relative)
    if name == "json_field":
        if not json_path:
            raise ScorerError("--scorer json_field requires --json-field <dotted.path>")
        return JsonField(path=json_path)
    if name == "script":
        if not script_command:
            raise ScorerError("--scorer script requires --script-command '<program> [args]'")
        return ScriptScorer(command=script_command)
    return SCORERS[name]()
