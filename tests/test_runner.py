"""Runner tests: control arm, grid size, budget, cache behaviour, scope, determinism."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from stopless.cache import ResponseCache
from stopless.corpus import load_corpus
from stopless.providers.base import Completion, ProviderError
from stopless.providers.mock import MockProvider
from stopless.runner import (
    BudgetExceeded,
    RunConfig,
    build_interventions,
    dry_run_summary,
    grid_size,
    run,
)
from stopless.scorers import build_scorer
from stopless.selectors import (
    LexicalClassElement,
    LexicalElement,
    NoopElement,
    StructuralElement,
    load_class,
)
from stopless.stopwords import load_stopword_list
from stopless.types import ModelDescriptor


class CountingProvider:
    """Wraps the toy model and counts calls, so budget and cache claims can be checked."""

    def __init__(self, inner: MockProvider | None = None) -> None:
        self.inner = inner or MockProvider()
        self.calls = 0

    @property
    def name(self) -> str:
        return "counting"

    def descriptor(self) -> ModelDescriptor:
        return self.inner.descriptor()

    def complete(self, prompt: str, system: str | None, repeat_index: int) -> Completion:
        self.calls += 1
        return self.inner.complete(prompt, system, repeat_index)


def make_config(corpus_path: Path, tmp_path: Path, **overrides: object) -> RunConfig:
    settings: dict[str, object] = {
        "corpus": load_corpus(corpus_path),
        "elements": [LexicalElement("not")],
        "provider": CountingProvider(),
        "scorer": build_scorer("exact_match"),
        "out_dir": tmp_path / "results",
        "repeats": 2,
        "resamples": 200,
        "cache": ResponseCache(directory=tmp_path / "cache", enabled=False),
        "stopword_list": load_stopword_list("en_nltk"),
    }
    settings.update(overrides)
    return RunConfig(**settings)  # type: ignore[arg-type]


class TestControlArm:
    def test_control_is_always_first_and_always_present(self) -> None:
        interventions = build_interventions([LexicalElement("not")])
        assert interventions[0].id == "noop"
        assert interventions[0].kind == "noop"
        assert interventions[0].is_control

    def test_control_cannot_be_removed_by_passing_a_noop(self) -> None:
        """An effect size without a control is not reportable, so it is not constructible."""
        interventions = build_interventions([NoopElement(), NoopElement()])
        assert [i.id for i in interventions] == ["noop"]

    def test_an_empty_element_list_still_yields_a_control(self) -> None:
        assert [i.id for i in build_interventions([])] == ["noop"]

    def test_duplicate_elements_are_collapsed(self) -> None:
        interventions = build_interventions([LexicalElement("not"), LexicalElement("NOT")])
        assert [i.id for i in interventions] == ["noop", "lexical:not"]

    def test_every_intervention_records_its_selector_and_implementation(self) -> None:
        intervention = build_interventions([LexicalElement("not")])[1]
        assert intervention.selector.type == "lexical"
        assert intervention.selector.value == "not"
        assert intervention.implementation.startswith("stopless.selectors")
        assert intervention.kind == "remove"


class TestGrid:
    def test_grid_size_counts_every_arm(self) -> None:
        assert grid_size(n_items=100, n_elements=4, repeats=3) == 100 * 5 * 3

    def test_dry_run_reports_fewer_calls_than_the_ceiling(self, tiny_corpus, tmp_path) -> None:
        """Unaffected items reuse the control response, so the ceiling overstates the cost."""
        config = make_config(tiny_corpus, tmp_path)
        summary = dry_run_summary(config)
        assert summary["arms"] == 2
        assert summary["items"] == 4
        assert summary["grid_ceiling"] == 4 * 2 * 2
        assert summary["reused_control"] == 4, "two items have no 'not' to remove"
        assert summary["model_calls"] < summary["grid_ceiling"]
        assert summary["estimated_prompt_tokens"] > 0

    def test_dry_run_makes_no_model_calls(self, tiny_corpus, tmp_path) -> None:
        provider = CountingProvider()
        dry_run_summary(make_config(tiny_corpus, tmp_path, provider=provider))
        assert provider.calls == 0


class TestBudget:
    def test_max_calls_stops_the_run(self, tiny_corpus, tmp_path) -> None:
        config = make_config(tiny_corpus, tmp_path, max_calls=3)
        with pytest.raises(BudgetExceeded, match="--max-calls 3"):
            run(config)

    def test_the_budget_is_actually_respected(self, tiny_corpus, tmp_path) -> None:
        provider = CountingProvider()
        config = make_config(tiny_corpus, tmp_path, max_calls=5, provider=provider)
        with pytest.raises(BudgetExceeded):
            run(config)
        assert provider.calls == 5


class TestCaching:
    def test_a_warm_cache_makes_no_model_calls(self, tiny_corpus, tmp_path) -> None:
        cache_dir = tmp_path / "cache"
        first = CountingProvider()
        run(
            make_config(
                tiny_corpus,
                tmp_path,
                provider=first,
                cache=ResponseCache(directory=cache_dir, enabled=True),
            )
        )
        assert first.calls > 0

        second = CountingProvider()
        result = run(
            make_config(
                tiny_corpus,
                tmp_path,
                provider=second,
                cache=ResponseCache(directory=cache_dir, enabled=True),
            )
        )
        assert second.calls == 0
        assert result.cache_stats["hits"] > 0
        assert result.model_calls == 0

    def test_unaffected_items_reuse_the_control_response(self, tiny_corpus, tmp_path) -> None:
        result = run(make_config(tiny_corpus, tmp_path))
        assert result.reused_control == 4, "t.0 and t.2 contain no 'not', across two repeats"


class TestTokenAccounting:
    """Token totals and `model_calls` must share a denominator.

    They did not, once: tokens accrued per *logical* trial while calls counted actual
    provider hits, so the footer could print `0 model calls` beside a six-figure token
    count. Both numbers are true of different things, and printing them side by side made
    a correct run look self-contradictory. The footer answers "what did this run send";
    `--dry-run` answers "what would a cold run send".
    """

    def test_a_fully_warm_cache_sends_no_tokens(self, tiny_corpus, tmp_path) -> None:
        cache_dir = tmp_path / "cache"
        first = run(
            make_config(
                tiny_corpus, tmp_path, cache=ResponseCache(directory=cache_dir, enabled=True)
            )
        )
        assert first.model_calls > 0
        assert first.prompt_tokens > 0

        warm = run(
            make_config(
                tiny_corpus, tmp_path, cache=ResponseCache(directory=cache_dir, enabled=True)
            )
        )
        assert warm.model_calls == 0
        assert warm.prompt_tokens == 0, "nothing was sent, so nothing was spent"

    def test_reused_control_arms_are_not_counted_as_tokens_sent(
        self, tiny_corpus, tmp_path
    ) -> None:
        """Two of the four items contain no 'not', so their ablated arm is never sent."""
        result = run(make_config(tiny_corpus, tmp_path))
        every_trial = run(make_config(tiny_corpus, tmp_path, elements=[LexicalElement("a")]))
        assert result.reused_control == 4
        assert every_trial.reused_control == 0
        assert result.prompt_tokens < every_trial.prompt_tokens

    def test_tokens_track_calls_not_trials(self, tiny_corpus, tmp_path) -> None:
        result = run(make_config(tiny_corpus, tmp_path))
        trials = len(result.trials)
        assert result.model_calls < trials, "this corpus has reusable arms"
        # Every sent request is at least one token, and no unsent one contributes.
        assert result.model_calls <= result.prompt_tokens
        assert result.tokens_source in {"estimated", "provider_usage"}

    def test_the_dry_run_prediction_matches_a_cold_cached_run(self, tiny_corpus, tmp_path) -> None:
        """--dry-run exists to size a run before paying for it, so it must agree with one.

        It predicts *distinct* requests, which is what a cold run with the cache on will
        send. In this corpus that is fewer than one per non-reused trial, because removing
        ``not`` from "Is a widget not a tool?" produces text byte-identical to the control
        prompt of "Is a widget a tool?" — a real request the run only pays for once.
        """
        predicted = dry_run_summary(make_config(tiny_corpus, tmp_path))
        actual = run(
            make_config(
                tiny_corpus,
                tmp_path,
                cache=ResponseCache(directory=tmp_path / "cold", enabled=True),
            )
        )
        assert predicted["model_calls"] == actual.model_calls

    def test_no_cache_sends_more_than_the_dry_run_predicted(self, tiny_corpus, tmp_path) -> None:
        """The gotcha that follows: --no-cache re-sends requests the prediction deduped."""
        predicted = dry_run_summary(make_config(tiny_corpus, tmp_path))
        uncached = run(make_config(tiny_corpus, tmp_path))
        assert uncached.model_calls > predicted["model_calls"]


class TestScope:
    def test_affected_scope_reports_only_the_items_that_contain_the_element(
        self, tiny_corpus, tmp_path
    ) -> None:
        result = run(make_config(tiny_corpus, tmp_path, scope="affected"))
        element = result.elements[0]
        assert element.occurrence_items == 2
        assert element.effect is not None
        assert element.effect.n_items == 2

    def test_all_scope_dilutes_the_effect_across_the_whole_corpus(
        self, tiny_corpus, tmp_path
    ) -> None:
        """The reason 'affected' is the default: a rare word's effect is halved here."""
        affected = run(make_config(tiny_corpus, tmp_path, scope="affected")).elements[0]
        everything = run(make_config(tiny_corpus, tmp_path, scope="all")).elements[0]
        assert affected.effect is not None
        assert everything.effect is not None
        assert everything.effect.n_items == 4
        assert abs(everything.effect.point_pp) == pytest.approx(
            abs(affected.effect.point_pp) / 2, rel=1e-6
        )

    def test_an_element_absent_from_the_corpus_is_skipped_not_scored_as_zero(
        self, tiny_corpus, tmp_path
    ) -> None:
        result = run(make_config(tiny_corpus, tmp_path, elements=[LexicalElement("zebra")]))
        element = result.elements[0]
        assert element.effect is None
        assert element.skipped_reason is not None
        assert "not present" in element.skipped_reason


class TestDeterminism:
    def test_a_noiseless_model_at_temperature_zero_is_deterministic(
        self, tiny_corpus, tmp_path
    ) -> None:
        result = run(make_config(tiny_corpus, tmp_path, provider=MockProvider(noise=0.0)))
        assert result.determinism == "deterministic"

    def test_a_single_repeat_can_never_claim_determinism(self, tiny_corpus, tmp_path) -> None:
        """CXS forbids claiming it without observing it, and one repeat observes nothing."""
        result = run(
            make_config(tiny_corpus, tmp_path, provider=MockProvider(noise=0.0), repeats=1)
        )
        assert result.determinism == "stochastic"
        assert any("repeats=1" in warning for warning in result.warnings)

    def test_a_varying_model_is_recorded_as_stochastic(self, tiny_corpus, tmp_path) -> None:
        """noise=0.5 flips on about half the draws, so repeats of a cell disagree.

        Note that noise=1.0 would be *deterministic* — it flips every time — which is why
        the check compares observed outputs rather than reading a configured flag.
        """
        result = run(
            make_config(tiny_corpus, tmp_path, provider=MockProvider(noise=0.5, seed=3), repeats=6)
        )
        assert result.determinism == "stochastic"

    def test_an_always_flipping_model_is_still_deterministic(self, tiny_corpus, tmp_path) -> None:
        """Determinism is about repeatability, not correctness. noise=1.0 always flips."""
        result = run(
            make_config(tiny_corpus, tmp_path, provider=MockProvider(noise=1.0, seed=3), repeats=4)
        )
        assert result.determinism == "deterministic"


class TestWarnings:
    def test_a_prompt_the_repair_pass_would_reformat_is_flagged(self, tmp_path) -> None:
        path = tmp_path / "messy.jsonl"
        path.write_text(
            '{"id": "m.0", "prompt": "Context: A widget is a tool.\\n'
            'Question: Is it not a tool ?", "expected": "no"}\n',
            encoding="utf-8",
        )
        result = run(make_config(path, tmp_path))
        assert any("repair pass would reformat" in warning for warning in result.warnings)

    def test_structural_elements_on_a_prompt_corpus_are_flagged(
        self, tiny_corpus, tmp_path
    ) -> None:
        result = run(
            make_config(tiny_corpus, tmp_path, elements=[StructuralElement("sentence", 0)])
        )
        assert any("structural elements" in warning for warning in result.warnings)


class TestErrors:
    def test_provider_failure_names_the_arm_and_the_item(self, tiny_corpus, tmp_path) -> None:
        class Broken:
            name = "broken"

            def descriptor(self) -> ModelDescriptor:
                return MockProvider().descriptor()

            def complete(self, prompt: str, system: str | None, repeat_index: int) -> Completion:
                raise ProviderError("upstream exploded")

        with pytest.raises(ProviderError, match=re.escape("arm 'noop', item 't.0'")):
            run(make_config(tiny_corpus, tmp_path, provider=Broken()))

    def test_repeats_must_be_at_least_one(self, tiny_corpus, tmp_path) -> None:
        with pytest.raises(ValueError, match="repeats"):
            make_config(tiny_corpus, tmp_path, repeats=0)


class TestIdenticalDifferences:
    def test_an_element_that_breaks_every_item_has_no_mde(self, tmp_path: Path) -> None:
        """All broken once printed MDE 0.0pp, as if the run could see anything at all."""

        class BreaksWithoutNot(CountingProvider):
            def complete(self, prompt: str, system: str | None, repeat_index: int) -> Completion:
                return Completion(text="no" if " not " in prompt else "yes")

        corpus = tmp_path / "all-negated.jsonl"
        row = '{"id": "%d", "prompt": "It is not open. Open?", "expected": "no"}'
        corpus.write_text("\n".join(row % n for n in range(5)), encoding="utf-8")
        result = run(make_config(corpus, tmp_path, provider=BreaksWithoutNot()))
        effect = result.elements[0].effect
        assert effect is not None
        assert effect.point_pp == -100.0
        assert effect.mde_pp is None


class TestReferenceList:
    @pytest.mark.parametrize(
        ("words", "patterns", "listed"),
        [
            (("not", "no"), "", True),
            (("not", "without"), "", False),
            (("not",), "patterns: [{label: x, regex: x}]", False),
        ],
    )
    def test_a_class_is_on_the_list_when_all_its_members_are(
        self,
        words: tuple[str, ...],
        patterns: str,
        listed: bool,
        tiny_corpus: Path,
        tmp_path: Path,
    ) -> None:
        """The class *name* was looked up, so a class of stopwords counted as not on the list."""
        lines = ["name: mine", "description: d", f"words: {json.dumps(words)}", patterns]
        (tmp_path / "mine.yaml").write_text("\n".join(lines), encoding="utf-8")
        element = LexicalClassElement(load_class("mine", tmp_path))
        result = run(make_config(tiny_corpus, tmp_path, elements=[element]))
        assert result.elements[0].on_reference_list is listed
