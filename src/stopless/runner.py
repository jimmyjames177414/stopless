"""Execute the grid: items × interventions × repeats, cache-aware and budgeted.

Three properties this module is responsible for, in order of how badly they hurt when they
are wrong:

**The control arm is mandatory.** :func:`build_interventions` puts ``noop`` first and
nothing can remove it. An effect size without a control is not reportable, so it is not
constructible either.

**Scope.** Measuring "the effect of removing ``not``" across items that never contained
``not`` dilutes the effect towards zero in proportion to how rare the word is — a corpus
where 10% of items contain a decisive word would report a tenth of its real effect and call
it low-information. The default ``--scope affected`` restricts each element's paired
analysis to the items where it actually occurs, and the reported ``n`` is that count.
``--scope all`` keeps the whole corpus if what you want is the corpus-wide cost of a rule.

**Unaffected items are never re-queried.** If an ablation leaves a prompt byte-identical,
the request is identical too, so it would be a cache hit anyway; the runner reuses the
control response directly and records ``reused_control``. Under ``--scope all`` those items
contribute a paired difference of exactly zero by construction — which is another reason
``affected`` is the default, and it is stated in the report rather than left to be inferred.
"""

from __future__ import annotations

import math
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from stopless.ablate import (
    DEFAULT_MASK_TOKEN,
    AblationMode,
    AblationResult,
    ablate,
    estimate_tokens,
    repair_would_alter,
    sha256_text,
)
from stopless.cache import ResponseCache
from stopless.classify import Classification, Thresholds, classify
from stopless.corpus import Corpus
from stopless.providers.base import Completion, Provider, ProviderError
from stopless.scorers import Scorer
from stopless.selectors.base import Element, NoopElement
from stopless.selectors.lexclass import LexicalClassElement
from stopless.stats import (
    DEFAULT_ALPHA,
    DEFAULT_POWER,
    DEFAULT_RESAMPLES,
    EffectEstimate,
    bootstrap_ci,
    holm_adjust,
    mean,
    observed_mde,
    paired_differences,
    permutation_p_value,
)
from stopless.stopwords import StopwordList
from stopless.types import Intervention, Outcome, Selector, Trial, Usage, new_id

__all__ = [
    "AblationTarget",
    "BudgetExceeded",
    "ElementResult",
    "RunConfig",
    "RunResult",
    "build_interventions",
    "dry_run_summary",
    "grid_size",
    "run",
    "stderr_progress",
]

AblationTarget = Literal["prompt", "system"]
Scope = Literal["affected", "all"]

CONTROL_ID = "noop"


class BudgetExceeded(RuntimeError):
    """``--max-calls`` was reached. Raw trials already written are still on disk."""


def build_interventions(elements: list[Element]) -> list[Intervention]:
    """Interventions for the run, control arm first and always present."""
    seen: set[str] = set()
    ordered: list[Element] = [NoopElement()]
    for element in elements:
        if element.id == CONTROL_ID or element.id in seen:
            continue
        seen.add(element.id)
        ordered.append(element)

    return [
        Intervention(
            id=element.id,
            kind="noop" if element.id == CONTROL_ID else "remove",
            selector=Selector(type=element.selector_type, value=element.selector_value),
            description=element.description,
            implementation=element.implementation,
            deterministic=True,
        )
        for element in ordered
    ]


def grid_size(n_items: int, n_elements: int, repeats: int) -> int:
    """Upper bound on model calls: every arm, every item, every repeat.

    The real number is lower — unaffected items reuse the control response and the cache
    absorbs repeats of identical prompts — so ``--dry-run`` reports both this ceiling and
    the count after those two effects are applied.
    """
    return n_items * (n_elements + 1) * repeats


@dataclass
class RunConfig:
    """Everything a run needs. Constructed by the CLI; also handy from Python."""

    corpus: Corpus
    elements: list[Element]
    provider: Provider
    scorer: Scorer
    out_dir: Path
    system: str | None = None
    repeats: int = 3
    ablation_mode: AblationMode = "delete"
    ablation_target: AblationTarget = "prompt"
    mask_token: str = DEFAULT_MASK_TOKEN
    scope: Scope = "affected"
    seed: int = 7
    max_calls: int | None = None
    cache: ResponseCache | None = None
    stopword_list: StopwordList | None = None
    thresholds: Thresholds = field(default_factory=Thresholds)
    resamples: int = DEFAULT_RESAMPLES
    alpha: float = DEFAULT_ALPHA
    power: float = DEFAULT_POWER
    experiment_id: str = ""
    progress: Callable[[str], None] | None = None

    def __post_init__(self) -> None:
        if self.repeats < 1:
            raise ValueError("--repeats must be >= 1")
        if not self.experiment_id:
            self.experiment_id = new_id()
        if self.cache is None:
            self.cache = ResponseCache(enabled=False)


@dataclass
class ElementResult:
    """One element's measured outcome, or the reason it has none."""

    element_id: str
    selector_type: str
    selector_value: str
    description: str
    label: str
    occurrence_items: int
    occurrence_spans: int
    control_score: float | None = None
    ablated_score: float | None = None
    effect: EffectEstimate | None = None
    classification: Classification | None = None
    token_delta: float = 0.0
    token_delta_source: str = "estimated"
    on_reference_list: bool = False
    skipped_reason: str | None = None

    @property
    def measured(self) -> bool:
        return self.effect is not None and self.classification is not None


@dataclass
class RunResult:
    """Everything the report writer needs, and nothing it has to recompute."""

    config: RunConfig
    interventions: list[Intervention]
    trials: list[Trial]
    outcomes: list[Outcome]
    elements: list[ElementResult]
    control_score: float
    n_items: int
    model_calls: int
    reused_control: int
    cache_stats: dict[str, int]
    determinism: str
    warnings: list[str]
    prompt_tokens: int | None
    completion_tokens: int | None
    tokens_source: str
    duration_s: float


def _element_by_id(elements: list[Element]) -> dict[str, Element]:
    return {element.id: element for element in elements}


def _on_reference_list(element: Element, listing: StopwordList | None) -> bool:
    """A word counts if it is listed, a whole class only if every one of its members is."""
    if listing is None:
        return False
    if isinstance(element, LexicalClassElement):
        members = element.lexical_class
        return not members.regex_specs and all(listing.covers(w) for w in members.word_terms)
    return listing.covers(element.selector_value)


def _ablate_for(element: Element, text: str, config: RunConfig) -> AblationResult:
    return ablate(
        text,
        element.spans(text),
        mode=config.ablation_mode,
        mask_token=config.mask_token,
    )


def run(config: RunConfig) -> RunResult:
    """Run the grid and compute every statistic. Does not write files — see ``report``."""
    started = time.monotonic()
    emit = config.progress or (lambda _message: None)
    cache = config.cache or ResponseCache(enabled=False)

    interventions = build_interventions(config.elements)
    elements_by_id = _element_by_id([NoopElement(), *config.elements])
    descriptor = config.provider.descriptor()
    identity = descriptor.cache_identity()

    warnings: list[str] = []
    for item in config.corpus:
        if repair_would_alter(item.prompt):
            warnings.append(
                f"item {item.id!r}: the repair pass would reformat this prompt even with no "
                f"ablation, so the ablated arm differs from the control in layout as well as "
                f"content. Normalise the prompt's whitespace/punctuation to remove the confound."
            )
            break
    if config.system and repair_would_alter(config.system):
        warnings.append(
            "the instruction/system text would be reformatted by the repair pass even with no "
            "ablation; the ablated arm differs from the control in layout as well as content."
        )
    if config.ablation_target == "prompt" and any(
        element.selector_type == "structural" for element in config.elements
    ):
        warnings.append(
            "structural elements were measured against per-item prompts: 'sentence[2]' means "
            "whatever the third sentence of each item happens to be, which only aggregates "
            "meaningfully across a corpus with a shared layout. `stopless instructions` does "
            "not have this problem, because there the ablated document is shared."
        )

    # ------------------------------------------------------------------ ablation plan
    # Precompute the ablated text for every (intervention, item) so the grid, the dry-run
    # count and the run itself all agree on exactly what will be sent.
    plans: dict[str, dict[str, AblationResult]] = {}
    system_ablations: dict[str, AblationResult] = {}
    for intervention in interventions:
        element = elements_by_id[intervention.id]
        if config.ablation_target == "system":
            base_text = config.system or ""
            system_ablations[intervention.id] = _ablate_for(element, base_text, config)
            plans[intervention.id] = {}
        else:
            plans[intervention.id] = {
                item.id: _ablate_for(element, item.prompt, config) for item in config.corpus
            }

    # ------------------------------------------------------------------------- execute
    trials: list[Trial] = []
    outcomes: list[Outcome] = []
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    responses: dict[tuple[str, str], list[str]] = defaultdict(list)
    control_responses: dict[tuple[str, int], Completion] = {}
    model_calls = 0
    reused_control = 0
    observed_prompt_tokens = 0
    observed_completion_tokens = 0
    estimated_prompt_tokens = 0
    usage_missing = False

    total_arms = len(interventions)
    for arm_index, intervention in enumerate(interventions):
        emit(f"[{arm_index + 1}/{total_arms}] {intervention.id}")
        for item in config.corpus:
            if config.ablation_target == "system":
                ablation = system_ablations[intervention.id]
                prompt_text = item.prompt
                system_text = ablation.text if config.system is not None else None
            else:
                ablation = plans[intervention.id][item.id]
                prompt_text = ablation.text
                system_text = config.system

            for repeat_index in range(config.repeats):
                is_control = intervention.id == CONTROL_ID
                unchanged = not ablation.changed and not is_control
                key = cache.key(identity, system_text, prompt_text, repeat_index)

                started_call = time.monotonic()
                cached = False
                made_call = False
                if unchanged and (item.id, repeat_index) in control_responses:
                    completion = control_responses[(item.id, repeat_index)]
                    cached = True
                    reused_control += 1
                else:
                    hit = cache.get(key)
                    if hit is not None:
                        completion = hit
                        cached = True
                    else:
                        if config.max_calls is not None and model_calls >= config.max_calls:
                            raise BudgetExceeded(
                                f"--max-calls {config.max_calls} reached after {model_calls} "
                                f"model calls (arm {intervention.id!r}, item {item.id!r}). "
                                f"Nothing was written: results are only written once a run "
                                f"completes. Responses already fetched are in the cache, so "
                                f"re-running with a larger budget will not pay for them twice. "
                                f"Use --dry-run to size the grid first."
                            )
                        try:
                            completion = config.provider.complete(
                                prompt_text, system_text, repeat_index
                            )
                        except ProviderError as exc:
                            raise ProviderError(
                                f"arm {intervention.id!r}, item {item.id!r}, repeat "
                                f"{repeat_index}: {exc}"
                            ) from exc
                        model_calls += 1
                        made_call = True
                        cache.put(key, completion)
                latency_ms = int((time.monotonic() - started_call) * 1000)

                if is_control:
                    control_responses[(item.id, repeat_index)] = completion

                # Token totals count only what was actually sent, so that they share a
                # denominator with `model_calls`. Accruing them per *logical* trial instead
                # made the two counters silently mean different things -- a run whose cache
                # served everything reported 0 calls beside a six-figure token count, and a
                # partially warm run reported a token figure that no longer matched its own
                # call count. Both are the same prompt text either way; the question the
                # footer answers is "what did this run send", and `--dry-run` answers "what
                # would a cold run send".
                if made_call:
                    if completion.prompt_tokens is None:
                        estimated_prompt_tokens += estimate_tokens(
                            (system_text or "") + "\n" + prompt_text
                        )
                        usage_missing = True
                    else:
                        observed_prompt_tokens += completion.prompt_tokens
                    if completion.completion_tokens is None:
                        usage_missing = True
                    else:
                        observed_completion_tokens += completion.completion_tokens

                if completion.prompt_tokens is None or completion.completion_tokens is None:
                    usage = None
                else:
                    usage = Usage(
                        prompt_tokens=completion.prompt_tokens,
                        completion_tokens=completion.completion_tokens,
                    )

                trial = Trial(
                    trial_id=new_id(),
                    experiment_id=config.experiment_id,
                    intervention_id=intervention.id,
                    item_id=item.id,
                    repeat_index=repeat_index,
                    model=descriptor,
                    prompt_sha256=sha256_text((system_text or "") + "\x1e" + prompt_text),
                    response_text=completion.text,
                    cached=cached,
                    latency_ms=latency_ms,
                    usage=usage,
                )
                trials.append(trial)
                responses[(intervention.id, item.id)].append(completion.text)

                result = config.scorer(completion.text, item.expected)
                outcomes.append(
                    Outcome(
                        trial_id=trial.trial_id,
                        scorer=config.scorer.name,
                        score=result.score,
                        passed=result.passed,
                        detail=result.detail,
                    )
                )
                scores[intervention.id][item.id].append(result.score)

    # ------------------------------------------------------------------------ analyse
    per_item: dict[str, dict[str, float]] = {
        arm: {item_id: mean(values) for item_id, values in by_item.items()}
        for arm, by_item in scores.items()
    }
    control = per_item[CONTROL_ID]
    control_score = mean(list(control.values())) if control else 0.0

    element_results: list[ElementResult] = []
    for intervention in interventions:
        if intervention.id == CONTROL_ID:
            continue
        element = elements_by_id[intervention.id]

        if config.ablation_target == "system":
            ablation = system_ablations[intervention.id]
            affected_ids = [item.id for item in config.corpus] if ablation.changed else []
            occurrence_spans = ablation.spans_removed
            token_deltas = [float(ablation.token_delta)] if ablation.changed else [0.0]
        else:
            per_item_ablations = plans[intervention.id]
            affected_ids = [i for i, a in per_item_ablations.items() if a.changed]
            occurrence_spans = sum(a.spans_removed for a in per_item_ablations.values())
            token_deltas = [float(per_item_ablations[i].token_delta) for i in affected_ids] or [0.0]

        label = str(getattr(element, "label", "") or "")
        base = ElementResult(
            element_id=intervention.id,
            selector_type=intervention.selector.type,
            selector_value=intervention.selector.value,
            description=intervention.description,
            label=label,
            occurrence_items=len(affected_ids),
            occurrence_spans=occurrence_spans,
            token_delta=mean(token_deltas),
            token_delta_source="estimated",
            on_reference_list=_on_reference_list(element, config.stopword_list),
        )

        if not affected_ids:
            base.skipped_reason = "not present in this corpus — nothing to remove"
            element_results.append(base)
            continue

        scope_ids = affected_ids if config.scope == "affected" else list(config.corpus.ids)
        differences = paired_differences(control, per_item[intervention.id], scope_ids)
        if len(differences) < 2:
            base.skipped_reason = (
                f"only {len(differences)} paired observation(s) — an interval needs at least 2"
            )
            element_results.append(base)
            continue

        point = mean(differences) * 100.0
        mde = observed_mde(differences, config.alpha, config.power)
        low, high = bootstrap_ci(differences, config.resamples, config.alpha, config.seed)
        estimate = EffectEstimate(
            point_pp=point,
            ci_low_pp=low * 100.0,
            ci_high_pp=high * 100.0,
            n_items=len(differences),
            repeats=config.repeats,
            p_value=permutation_p_value(differences, config.resamples, config.seed),
            mde_pp=mde * 100.0 if math.isfinite(mde) else None,
        )
        base.effect = estimate
        base.control_score = mean([control[i] for i in scope_ids if i in control])
        base.ablated_score = mean(
            [per_item[intervention.id][i] for i in scope_ids if i in per_item[intervention.id]]
        )
        element_results.append(base)

    # Holm correction across every element that produced a p-value, then classify.
    measured = [r for r in element_results if r.effect is not None and r.effect.p_value is not None]
    raw_p_values: list[float] = []
    for candidate in measured:
        if candidate.effect is not None and candidate.effect.p_value is not None:
            raw_p_values.append(candidate.effect.p_value)
    adjusted = holm_adjust(raw_p_values)
    for element_result, p_holm in zip(measured, adjusted, strict=True):
        current = element_result.effect
        if current is None:  # pragma: no cover - filtered above
            continue
        element_result.effect = EffectEstimate(
            point_pp=current.point_pp,
            ci_low_pp=current.ci_low_pp,
            ci_high_pp=current.ci_high_pp,
            n_items=current.n_items,
            repeats=current.repeats,
            p_value=current.p_value,
            p_holm=p_holm,
            mde_pp=current.mde_pp,
        )
    for element_result in element_results:
        if element_result.effect is not None:
            element_result.classification = classify(
                element_result.effect,
                on_reference_list=element_result.on_reference_list,
                thresholds=config.thresholds,
            )

    determinism = _determinism(responses, descriptor.params, config.repeats)
    if determinism == "stochastic" and config.repeats == 1:
        warnings.append(
            "repeats=1, so identical outputs could not be verified and the run is recorded as "
            "stochastic. Use --repeats 3 or more before trusting a narrow interval."
        )

    return RunResult(
        config=config,
        interventions=interventions,
        trials=trials,
        outcomes=outcomes,
        elements=element_results,
        control_score=control_score,
        n_items=len(config.corpus),
        model_calls=model_calls,
        reused_control=reused_control,
        cache_stats=cache.stats(),
        determinism=determinism,
        warnings=warnings,
        # Mixed sources are possible in principle (one provider reporting usage, another
        # not), so the total is the sum of both and the label degrades to "estimated" the
        # moment any single call went unaccounted for. Overstating provenance is the one
        # failure this whole module exists to avoid.
        prompt_tokens=observed_prompt_tokens + estimated_prompt_tokens,
        completion_tokens=None if usage_missing else observed_completion_tokens,
        tokens_source="estimated" if usage_missing else "provider_usage",
        duration_s=time.monotonic() - started,
    )


def _determinism(
    responses: dict[tuple[str, str], list[str]],
    params: dict[str, object],
    repeats: int,
) -> str:
    """CXS forbids claiming ``deterministic`` without having observed it.

    So the claim requires two things at once: temperature 0 *and* every repeat of every
    cell actually coming back byte-identical. One repeat proves nothing and is recorded as
    stochastic.
    """
    temperature = params.get("temperature")
    if temperature is not None and float(str(temperature)) != 0.0:
        return "stochastic"
    if repeats < 2:
        return "stochastic"
    for texts in responses.values():
        if len(set(texts)) > 1:
            return "stochastic"
    return "deterministic"


def dry_run_summary(config: RunConfig) -> dict[str, int]:
    """Exact call accounting *before* spending anything (SHARED-FOUNDATION D5)."""
    interventions = build_interventions(config.elements)
    elements_by_id = _element_by_id([NoopElement(), *config.elements])
    n_items = len(config.corpus)

    ceiling = grid_size(n_items, len(interventions) - 1, config.repeats)
    distinct_prompts: set[str] = set()
    reused = 0
    estimated_prompt_tokens = 0

    for intervention in interventions:
        element = elements_by_id[intervention.id]
        for item in config.corpus:
            if config.ablation_target == "system":
                ablation = _ablate_for(element, config.system or "", config)
                sent = (ablation.text or "") + "\x1e" + item.prompt
                changed = ablation.changed or intervention.id == CONTROL_ID
            else:
                ablation = _ablate_for(element, item.prompt, config)
                sent = (config.system or "") + "\x1e" + ablation.text
                changed = ablation.changed or intervention.id == CONTROL_ID
            if not changed:
                reused += config.repeats
                continue
            for repeat_index in range(config.repeats):
                fingerprint = f"{sent}\x1e{repeat_index}"
                if fingerprint not in distinct_prompts:
                    distinct_prompts.add(fingerprint)
                    estimated_prompt_tokens += estimate_tokens(sent)

    return {
        "arms": len(interventions),
        "items": n_items,
        "repeats": config.repeats,
        "grid_ceiling": ceiling,
        "reused_control": reused,
        "model_calls": len(distinct_prompts),
        "estimated_prompt_tokens": estimated_prompt_tokens,
    }


def stderr_progress(message: str) -> None:
    print(message, file=sys.stderr)
