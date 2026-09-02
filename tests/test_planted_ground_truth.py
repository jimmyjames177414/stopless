"""The project's proof that it works: can Stopless find importance that was planted?

A tool that measures which words matter should be able to find a word that was deliberately
made to matter. So this test does not stub anything out. It builds a corpus, runs the whole
pipeline — selectors, ablation, repair, the runner, the scorer, the bootstrap, Holm, the
classifier, the reference-list intersection — against a toy model that genuinely changes its
answer when ``not`` is removed, and asserts that ``not`` comes out the other end labelled
``anti-stopword``.

Nothing in the pipeline is told which word to find. The ground truth lives in the model's
behaviour, and the answer has to be *measured* out of it.

``test_the_test_can_fail`` is the other half. A test that passes for the wrong reason guards
nothing, so that one breaks the classifier's interval rule on purpose and checks that this
file would have caught it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stopless.cache import ResponseCache
from stopless.classify import Thresholds, classify
from stopless.corpus import load_corpus
from stopless.providers.mock import MockProvider
from stopless.runner import RunConfig, run
from stopless.scorers import build_scorer
from stopless.selectors import LexicalElement
from stopless.stats import EffectEstimate
from stopless.stopwords import load_stopword_list

NOUNS = ["widget", "gadget", "sprocket", "flange", "grommet", "bracket", "washer", "spindle"]
CATEGORIES = ["tool", "plant", "mineral", "vehicle"]


def planted_corpus(path: Path, n_items: int = 60) -> Path:
    """Half the items hinge on ``not``; the other half carry inert decoration.

    ``please`` is the control word. The toy model ignores it by construction, so if the
    pipeline ever reports ``please`` as mattering, the pipeline is broken — which is a more
    useful assertion than any amount of checking that ``not`` matters.
    """
    lines = []
    for index in range(n_items):
        noun = NOUNS[index % len(NOUNS)]
        category = CATEGORIES[index % len(CATEGORIES)]
        other = CATEGORIES[(index + 1) % len(CATEGORIES)]
        negated = index % 2 == 1
        matches = index % 4 < 2

        target = category if matches else other
        if negated:
            question = f"Is a {noun} not a {target}?"
            expected = "no" if matches else "yes"
        else:
            question = f"Is a {noun} a {target}?"
            expected = "yes" if matches else "no"
        if index % 3 == 0:
            question = "Please, " + question[0].lower() + question[1:]

        lines.append(
            json.dumps(
                {
                    "id": f"p.{index:03d}",
                    "prompt": f"Context: A {noun} is a {category}.\nQuestion: {question}",
                    "expected": expected,
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def planted_run(tmp_path_factory: pytest.TempPathFactory):
    directory = tmp_path_factory.mktemp("planted")
    corpus = load_corpus(planted_corpus(directory / "planted.jsonl"))
    config = RunConfig(
        corpus=corpus,
        elements=[LexicalElement("not"), LexicalElement("please"), LexicalElement("a")],
        provider=MockProvider(noise=0.02, seed=11),
        scorer=build_scorer("exact_match"),
        out_dir=directory / "results",
        repeats=5,
        seed=11,
        resamples=2000,
        cache=ResponseCache(enabled=False),
        stopword_list=load_stopword_list("en_nltk"),
    )
    return run(config)


def element(result, element_id: str):
    for candidate in result.elements:
        if candidate.element_id == element_id:
            return candidate
    raise AssertionError(f"{element_id} missing from the run")


class TestStoplessFindsThePlantedAntiStopword:
    def test_not_is_classified_as_an_anti_stopword(self, planted_run) -> None:
        found = element(planted_run, "lexical:not")
        assert found.classification is not None
        assert found.classification.band == "anti-stopword", (
            "Stopless failed to find a word the model demonstrably depends on. "
            f"Got band={found.classification.band} effect={found.effect}"
        )

    def test_the_effect_is_negative_and_the_whole_interval_is_below_zero(self, planted_run) -> None:
        effect = element(planted_run, "lexical:not").effect
        assert effect is not None
        assert effect.point_pp < -50.0
        assert effect.ci_high_pp < 0.0

    def test_the_finding_survives_multiplicity_correction(self, planted_run) -> None:
        effect = element(planted_run, "lexical:not").effect
        assert effect is not None
        assert effect.p_holm is not None
        assert effect.p_holm < 0.01

    def test_the_intersection_with_the_reference_list_is_what_makes_it_anti(
        self, planted_run
    ) -> None:
        """`not` is on the NLTK list. Off the list, the identical measurement is must-keep."""
        found = element(planted_run, "lexical:not")
        assert found.on_reference_list
        assert found.effect is not None
        assert classify(found.effect, on_reference_list=False).band == "must-keep"

    def test_it_was_measured_only_on_the_items_that_contain_the_word(self, planted_run) -> None:
        found = element(planted_run, "lexical:not")
        assert found.occurrence_items == 30
        assert found.effect is not None
        assert found.effect.n_items == 30


class TestStoplessDoesNotInventImportance:
    def test_the_inert_control_word_is_not_flagged_as_mattering(self, planted_run) -> None:
        """The more important half of the claim: no effect where there is none to find."""
        found = element(planted_run, "lexical:please")
        assert found.classification is not None
        assert found.classification.band not in {"anti-stopword", "must-keep"}
        assert found.effect is not None
        assert found.effect.ci_high_pp > -3.0

    def test_a_ubiquitous_article_is_not_flagged_either(self, planted_run) -> None:
        found = element(planted_run, "lexical:a")
        assert found.classification is not None
        assert found.classification.band not in {"anti-stopword", "must-keep"}

    def test_the_control_arm_scores_well(self, planted_run) -> None:
        """If the control cannot answer the questions, nothing downstream means anything."""
        assert planted_run.control_score > 0.9


class TestTheTestCanFail:
    """Prove the guard bites. A test that passes for the wrong reason guards nothing."""

    def test_a_point_estimate_classifier_would_be_caught_here(self, planted_run) -> None:
        """Simulate the regression this suite exists to catch: banding on the midpoint.

        Take the real measured effect for `not`, keep its point estimate, and widen the
        interval until it straddles zero — the state of an underpowered run. A classifier
        that read the point estimate would still say `must-keep`. The real one must not.
        """
        real = element(planted_run, "lexical:not").effect
        assert real is not None

        underpowered = EffectEstimate(
            point_pp=real.point_pp,
            ci_low_pp=min(real.point_pp - 20.0, -20.0),
            ci_high_pp=20.0,
            n_items=real.n_items,
            repeats=real.repeats,
        )
        assert underpowered.point_pp < -50.0, "the midpoint still looks decisive"
        assert underpowered.straddles_zero, "but the interval does not exclude zero"
        assert classify(underpowered, on_reference_list=True).band == "task-dependent"

    def test_loosening_the_thresholds_changes_the_verdict(self, planted_run) -> None:
        """Confirms the band is genuinely threshold-driven and not hard-coded to the word."""
        real = element(planted_run, "lexical:not").effect
        assert real is not None
        blunt = Thresholds(safe_pp=95.0, material_pp=99.0)
        assert classify(real, on_reference_list=True, thresholds=blunt).band != "anti-stopword"

    def test_a_model_that_ignores_negation_yields_no_finding(
        self, tmp_path_factory: pytest.TempPathFactory
    ) -> None:
        """Remove the planted dependency and the finding must disappear.

        The toy model only resolves negation when its system prompt says to. Give it one
        that does not, and `not` stops mattering — so Stopless must stop reporting that it
        does. This is the reverse direction of the same proof: the pipeline is reading the
        model, not the word list.
        """
        directory = tmp_path_factory.mktemp("no_negation")
        corpus = load_corpus(planted_corpus(directory / "planted.jsonl"))
        result = run(
            RunConfig(
                corpus=corpus,
                elements=[LexicalElement("not")],
                provider=MockProvider(noise=0.02, seed=11),
                scorer=build_scorer("contains"),
                out_dir=directory / "results",
                system="Answer in lowercase with a single word. Ignore everything else.",
                repeats=5,
                seed=11,
                resamples=2000,
                cache=ResponseCache(enabled=False),
                stopword_list=load_stopword_list("en_nltk"),
            )
        )
        found = element(result, "lexical:not")
        assert found.classification is not None
        assert found.classification.band not in {"anti-stopword", "must-keep"}, (
            "Stopless reported that removing 'not' hurts a model that never read it. "
            "That would mean the finding comes from the word list, not the measurement."
        )
