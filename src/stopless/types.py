"""CXS v0.1 core objects, as typed dataclasses.

These mirror ``schemas/*.schema.json`` exactly. The schemas are the normative definition
(CXS is a *file format*, not a library — see ``docs/cxs.md``); these dataclasses exist so
that Stopless's own writers are type-checked. ``tests/test_cxs_conformance.py`` validates
real output from a real run against the vendored schemas, which is the only thing that
makes the conformance claim meaningful.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

__all__ = [
    "CXS_VERSION",
    "ContextUnit",
    "Intervention",
    "InterventionKind",
    "ModelDescriptor",
    "Outcome",
    "RunManifest",
    "Selector",
    "Trial",
    "new_id",
    "utc_now",
]

CXS_VERSION = "0.1"

UnitKind = Literal[
    "system",
    "instruction",
    "message",
    "document",
    "tool_schema",
    "tool_result",
    "memory",
    "paragraph",
    "sentence",
    "phrase",
    "token",
]

InterventionKind = Literal["remove", "replace", "reorder", "noop"]

Determinism = Literal["deterministic", "stochastic"]

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_id(rng: random.Random | None = None) -> str:
    """A ULID-style sortable identifier: 48-bit ms timestamp + 80 random bits.

    Implemented here rather than pulled in as a dependency; ``uvx stopless`` should not
    pay an install cost for twenty lines.
    """
    r = rng or random.SystemRandom()
    value = (int(time.time() * 1000) << 80) | r.getrandbits(80)
    out = []
    for _ in range(26):
        out.append(_CROCKFORD[value & 0x1F])
        value >>= 5
    return "".join(reversed(out))


def utc_now() -> str:
    """RFC 3339 / ISO 8601 timestamp in UTC, seconds precision, ``Z`` suffix.

    ``SOURCE_DATE_EPOCH`` is honoured so a documentation run can be made reproducible.
    """
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    moment = (
        datetime.fromtimestamp(int(epoch), tz=timezone.utc)
        if epoch and epoch.isdigit()
        else datetime.now(tz=timezone.utc)
    )
    return moment.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _prune(obj: Any) -> Any:
    """Drop ``None`` values from nested dicts, keeping explicit nulls the schema requires."""
    if isinstance(obj, dict):
        return {k: _prune(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_prune(v) for v in obj]
    return obj


@dataclass(frozen=True)
class ModelDescriptor:
    """Identifies *what was asked*, precisely enough to re-run it."""

    provider: str
    model: str
    params: dict[str, Any]
    observed_at: str = field(default_factory=utc_now)
    base_url: str | None = None

    def to_json(self) -> dict[str, Any]:
        return _prune(asdict(self))  # type: ignore[no-any-return]

    def cache_identity(self) -> str:
        """The part of the descriptor that changes the response, for cache keying."""
        items = sorted(self.params.items())
        rendered = ";".join(f"{k}={v!r}" for k, v in items)
        return f"{self.provider}|{self.base_url or ''}|{self.model}|{rendered}"


@dataclass(frozen=True)
class ContextUnit:
    """An addressable, removable piece of the context."""

    id: str
    kind: UnitKind
    text: str
    removable: bool = True
    parent: str | None = None
    token_estimate: int | None = None

    def to_json(self) -> dict[str, Any]:
        return _prune(asdict(self))  # type: ignore[no-any-return]


@dataclass(frozen=True)
class Selector:
    """How an intervention chooses what to touch."""

    type: str
    value: str

    def to_json(self) -> dict[str, Any]:
        return {"type": self.type, "value": self.value}


@dataclass(frozen=True)
class Intervention:
    """A named, reproducible transformation of the context.

    ``kind="noop"`` is the control arm and is mandatory in any reported experiment.
    """

    id: str
    kind: InterventionKind
    selector: Selector
    description: str
    implementation: str
    deterministic: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "selector": self.selector.to_json(),
            "description": self.description,
            "deterministic": self.deterministic,
            "implementation": self.implementation,
        }

    @property
    def is_control(self) -> bool:
        return self.kind == "noop"


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    def to_json(self) -> dict[str, Any]:
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens}


@dataclass(frozen=True)
class Trial:
    """One execution. Raw, never aggregated in place."""

    trial_id: str
    experiment_id: str
    intervention_id: str
    item_id: str
    repeat_index: int
    model: ModelDescriptor
    prompt_sha256: str
    response_text: str
    cached: bool
    latency_ms: int
    observed_at: str = field(default_factory=utc_now)
    usage: Usage | None = None
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "experiment_id": self.experiment_id,
            "intervention_id": self.intervention_id,
            "item_id": self.item_id,
            "repeat_index": self.repeat_index,
            "model": self.model.to_json(),
            "prompt_sha256": self.prompt_sha256,
            "response_text": self.response_text,
            "cached": self.cached,
            "latency_ms": self.latency_ms,
            "usage": self.usage.to_json() if self.usage else None,
            "error": self.error,
            "observed_at": self.observed_at,
        }


@dataclass(frozen=True)
class Outcome:
    """The scored result of a trial.

    Kept separate from :class:`Trial` so a run can be re-scored without re-calling the
    model — this is what makes cached results reusable across scorers.

    ``verdict`` was added in CXS 0.1.1 because ``passed`` is a boolean and so cannot carry a
    third outcome: squashing ``inconclusive`` into ``passed: false`` reports an unresolved
    trial as a failure. All six Stopless scorers are binary, so it never produces
    ``inconclusive`` or ``error`` — but it emits ``verdict`` anyway, since deriving it costs
    nothing and a reader that understands only ``verdict`` would otherwise skip every record
    Stopless writes. The spec requires the two to agree when both are present, which
    :meth:`to_json` guarantees by deriving one from the other.
    """

    trial_id: str
    scorer: str
    score: float
    passed: bool
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        return "true" if self.passed else "false"

    def to_json(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "scorer": self.scorer,
            "score": self.score,
            "passed": self.passed,
            "verdict": self.verdict,
            "detail": self.detail,
        }


@dataclass
class RunManifest:
    """The reproducibility envelope. Written once per run."""

    experiment_id: str
    tool_version: str
    models: list[ModelDescriptor]
    interventions: list[Intervention]
    dataset: dict[str, Any]
    scorer: str
    repeats: int
    seed: int
    determinism: Determinism
    cache: dict[str, int]
    totals: dict[str, Any]
    environment: dict[str, str]
    notes: str = ""
    created_at: str = field(default_factory=utc_now)
    tool_name: str = "stopless"

    def to_json(self) -> dict[str, Any]:
        return {
            "cxs_version": CXS_VERSION,
            "experiment_id": self.experiment_id,
            "tool": {"name": self.tool_name, "version": self.tool_version},
            "created_at": self.created_at,
            "models": [m.to_json() for m in self.models],
            "interventions": [i.to_json() for i in self.interventions],
            "dataset": self.dataset,
            "scorer": self.scorer,
            "repeats": self.repeats,
            "seed": self.seed,
            "determinism": self.determinism,
            "cache": self.cache,
            "totals": self.totals,
            "environment": self.environment,
            "notes": self.notes,
        }
