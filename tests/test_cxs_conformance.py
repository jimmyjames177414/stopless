"""CXS v0.1 conformance, asserted on a real run of Stopless's own demo.

The spec is explicit that conformance is a claim about *files*, and that no project may
claim it without a test that validates its own output. So this file runs the offline
cassette demo end to end and validates what lands on disk against the vendored schemas.
Validating a hand-written fixture instead would prove only that someone can write JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from stopless.cache import ResponseCache
from stopless.corpus import load_corpus
from stopless.providers.cassette import CassetteProvider
from stopless.report import write_results
from stopless.runner import RunConfig, run
from stopless.scorers import build_scorer
from stopless.selectors import LexicalElement
from stopless.stopwords import load_stopword_list
from stopless.types import CXS_VERSION


@pytest.fixture(scope="module")
def registry(schema_dir: Path) -> Registry:
    """Resolve the relative $refs between the vendored schema files."""
    resources = []
    for path in sorted(schema_dir.glob("*.schema.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        resource = Resource.from_contents(document, default_specification=DRAFT202012)
        resources.append((path.name, resource))
        resources.append((document["$id"], resource))
    return Registry().with_resources(resources)


def validator(schema_dir: Path, registry: Registry, name: str) -> Draft202012Validator:
    schema = json.loads((schema_dir / name).read_text(encoding="utf-8"))
    return Draft202012Validator(schema, registry=registry)


@pytest.fixture(scope="module")
def demo_results(tmp_path_factory: pytest.TempPathFactory, negation_qa_dir: Path) -> Path:
    """A real run of the shipped offline demo, written to a CXS results directory."""
    corpus = load_corpus(negation_qa_dir / "prompts.jsonl").head(20)
    provider = CassetteProvider.load(negation_qa_dir / "cassette.json")
    config = RunConfig(
        corpus=corpus,
        elements=[LexicalElement("not"), LexicalElement("please")],
        provider=provider,
        scorer=build_scorer("exact_match"),
        out_dir=tmp_path_factory.mktemp("cxs") / "results",
        repeats=5,
        resamples=500,
        cache=ResponseCache(enabled=False),
        stopword_list=load_stopword_list(),
    )
    result = run(config)
    write_results(result, config.out_dir, command="analyze", provenance=provider.provenance())
    return config.out_dir


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class TestConformance:
    def test_the_documented_files_are_all_written(self, demo_results: Path) -> None:
        for name in (
            "manifest.json",
            "interventions.json",
            "trials.jsonl",
            "outcomes.jsonl",
            "report.json",
            "report.md",
            "signal-map.json",
        ):
            assert (demo_results / name).is_file(), f"{name} missing from the results directory"

    def test_the_manifest_validates(self, demo_results: Path, schema_dir: Path, registry) -> None:
        manifest = json.loads((demo_results / "manifest.json").read_text(encoding="utf-8"))
        validator(schema_dir, registry, "run_manifest.schema.json").validate(manifest)
        assert manifest["cxs_version"] == CXS_VERSION

    def test_every_trial_validates(self, demo_results: Path, schema_dir: Path, registry) -> None:
        check = validator(schema_dir, registry, "trial.schema.json")
        trials = read_jsonl(demo_results / "trials.jsonl")
        assert trials
        for trial in trials:
            check.validate(trial)

    def test_every_outcome_validates(self, demo_results: Path, schema_dir: Path, registry) -> None:
        check = validator(schema_dir, registry, "outcome.schema.json")
        outcomes = read_jsonl(demo_results / "outcomes.jsonl")
        assert outcomes
        for outcome in outcomes:
            check.validate(outcome)

    def test_every_intervention_validates(
        self, demo_results: Path, schema_dir: Path, registry
    ) -> None:
        check = validator(schema_dir, registry, "intervention.schema.json")
        interventions = json.loads((demo_results / "interventions.json").read_text("utf-8"))
        for intervention in interventions:
            check.validate(intervention)

    def test_the_schemas_are_themselves_valid(self, schema_dir: Path) -> None:
        for path in sorted(schema_dir.glob("*.schema.json")):
            document = json.loads(path.read_text(encoding="utf-8"))
            Draft202012Validator.check_schema(document)

    def test_the_seven_cxs_objects_are_all_vendored(self, schema_dir: Path) -> None:
        assert {path.name for path in schema_dir.glob("*.schema.json")} == {
            "model_descriptor.schema.json",
            "context_unit.schema.json",
            "intervention.schema.json",
            "trial.schema.json",
            "outcome.schema.json",
            "failure_predicate.schema.json",
            "run_manifest.schema.json",
        }


class TestSpecInvariants:
    def test_the_manifest_contains_exactly_one_control_arm(self, demo_results: Path) -> None:
        manifest = json.loads((demo_results / "manifest.json").read_text(encoding="utf-8"))
        controls = [i for i in manifest["interventions"] if i["kind"] == "noop"]
        assert len(controls) == 1

    def test_trials_are_one_per_line_and_never_aggregated(self, demo_results: Path) -> None:
        trials = read_jsonl(demo_results / "trials.jsonl")
        manifest = json.loads((demo_results / "manifest.json").read_text(encoding="utf-8"))
        expected = (
            manifest["dataset"]["n_items"] * len(manifest["interventions"]) * manifest["repeats"]
        )
        assert len(trials) == expected

    def test_outcomes_reference_real_trials(self, demo_results: Path) -> None:
        """The split is what lets a run be re-scored without re-calling the model."""
        trial_ids = {trial["trial_id"] for trial in read_jsonl(demo_results / "trials.jsonl")}
        outcomes = read_jsonl(demo_results / "outcomes.jsonl")
        assert len(outcomes) == len(trial_ids)
        assert all(outcome["trial_id"] in trial_ids for outcome in outcomes)

    def test_determinism_is_never_claimed_without_evidence(self, demo_results: Path) -> None:
        manifest = json.loads((demo_results / "manifest.json").read_text(encoding="utf-8"))
        if manifest["determinism"] == "deterministic":
            responses: dict[tuple[str, str], set[str]] = {}
            for trial in read_jsonl(demo_results / "trials.jsonl"):
                key = (trial["intervention_id"], trial["item_id"])
                responses.setdefault(key, set()).add(trial["response_text"])
            assert all(len(texts) == 1 for texts in responses.values())
            assert manifest["repeats"] > 1

    def test_the_dataset_hash_is_recorded(self, demo_results: Path) -> None:
        manifest = json.loads((demo_results / "manifest.json").read_text(encoding="utf-8"))
        assert len(manifest["dataset"]["sha256"]) == 64

    def test_estimated_token_totals_are_labelled_as_estimated(self, demo_results: Path) -> None:
        """A heuristic count must never be indistinguishable from provider accounting."""
        manifest = json.loads((demo_results / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["totals"]["tokens_source"] in {"provider_usage", "estimated"}

    def test_the_provenance_of_a_replayed_run_reaches_the_manifest(
        self, demo_results: Path
    ) -> None:
        manifest = json.loads((demo_results / "manifest.json").read_text(encoding="utf-8"))
        assert "synthetic/mock provider" in manifest["notes"]


class TestSchemasActuallyReject:
    """A schema nobody can fail is a schema nobody is checking."""

    def test_a_trial_without_a_repeat_index_is_rejected(
        self, demo_results: Path, schema_dir: Path, registry
    ) -> None:
        trial = read_jsonl(demo_results / "trials.jsonl")[0]
        del trial["repeat_index"]
        with pytest.raises(jsonschema.ValidationError):
            validator(schema_dir, registry, "trial.schema.json").validate(trial)

    def test_a_score_outside_zero_to_one_is_rejected(
        self, demo_results: Path, schema_dir: Path, registry
    ) -> None:
        outcome = read_jsonl(demo_results / "outcomes.jsonl")[0]
        outcome["score"] = 1.5
        with pytest.raises(jsonschema.ValidationError):
            validator(schema_dir, registry, "outcome.schema.json").validate(outcome)

    def test_an_unknown_verdict_is_rejected(
        self, demo_results: Path, schema_dir: Path, registry
    ) -> None:
        outcome = read_jsonl(demo_results / "outcomes.jsonl")[0]
        outcome["verdict"] = "maybe"
        with pytest.raises(jsonschema.ValidationError):
            validator(schema_dir, registry, "outcome.schema.json").validate(outcome)


class TestVerdictField:
    """CXS 0.1.1 added Outcome.verdict, optional and additive."""

    def test_every_outcome_carries_a_verdict_that_agrees_with_passed(
        self, demo_results: Path
    ) -> None:
        """The spec requires the two to agree wherever both are present."""
        outcomes = read_jsonl(demo_results / "outcomes.jsonl")
        assert outcomes
        for outcome in outcomes:
            assert outcome["verdict"] in {"true", "false"}
            assert outcome["verdict"] == ("true" if outcome["passed"] else "false")

    def test_stopless_never_emits_inconclusive_or_error(self, demo_results: Path) -> None:
        """All six scorers are binary; a third verdict would mean one of them changed."""
        verdicts = {o["verdict"] for o in read_jsonl(demo_results / "outcomes.jsonl")}
        assert verdicts <= {"true", "false"}

    def test_the_schema_accepts_a_third_verdict_from_another_producer(
        self, demo_results: Path, schema_dir: Path, registry
    ) -> None:
        """A vendored schema that rejects conformant files is worse than no schema.

        A producer emitting `inconclusive` must omit `passed` rather than guess, so a reader
        that understands only `passed` skips the record instead of misreading it.
        """
        check = validator(schema_dir, registry, "outcome.schema.json")
        for verdict in ("inconclusive", "error"):
            check.validate(
                {
                    "trial_id": "01J",
                    "scorer": "ltl3:v1",
                    "score": 0.0,
                    "verdict": verdict,
                    "detail": {},
                }
            )

    def test_the_schema_still_accepts_a_plain_0_1_outcome(self, schema_dir: Path, registry) -> None:
        """Nothing written against 0.1 becomes invalid."""
        validator(schema_dir, registry, "outcome.schema.json").validate(
            {"trial_id": "01J", "scorer": "exact_match:v1", "score": 1.0, "passed": True}
        )

    def test_the_schema_rejects_a_guessed_boolean_beside_a_third_verdict(
        self, schema_dir: Path, registry
    ) -> None:
        """`inconclusive` with `passed: false` is the exact bug 0.1.1 exists to prevent."""
        with pytest.raises(jsonschema.ValidationError):
            validator(schema_dir, registry, "outcome.schema.json").validate(
                {
                    "trial_id": "01J",
                    "scorer": "ltl3:v1",
                    "score": 0.0,
                    "passed": False,
                    "verdict": "inconclusive",
                }
            )

    def test_the_schema_rejects_a_verdict_that_contradicts_passed(
        self, schema_dir: Path, registry
    ) -> None:
        """The spec's agreement rule, machine-checked rather than left as prose."""
        check = validator(schema_dir, registry, "outcome.schema.json")
        for passed, verdict in ((True, "false"), (False, "true")):
            with pytest.raises(jsonschema.ValidationError):
                check.validate(
                    {
                        "trial_id": "01J",
                        "scorer": "exact_match:v1",
                        "score": 1.0,
                        "passed": passed,
                        "verdict": verdict,
                    }
                )

    def test_the_schema_rejects_an_outcome_that_states_no_result(
        self, schema_dir: Path, registry
    ) -> None:
        with pytest.raises(jsonschema.ValidationError):
            validator(schema_dir, registry, "outcome.schema.json").validate(
                {"trial_id": "01J", "scorer": "exact_match:v1", "score": 1.0}
            )

    def test_the_manifest_does_not_claim_the_newer_spec_version(self, demo_results: Path) -> None:
        """Stopless uses none of the behaviour 0.1.1 exists to enable, so it stays at 0.1."""
        manifest = json.loads((demo_results / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["cxs_version"] == "0.1"

    def test_a_manifest_with_the_wrong_cxs_version_is_rejected(
        self, demo_results: Path, schema_dir: Path, registry
    ) -> None:
        manifest = json.loads((demo_results / "manifest.json").read_text(encoding="utf-8"))
        manifest["cxs_version"] = "0.2"
        with pytest.raises(jsonschema.ValidationError):
            validator(schema_dir, registry, "run_manifest.schema.json").validate(manifest)

    def test_an_unknown_intervention_kind_is_rejected(self, schema_dir: Path, registry) -> None:
        with pytest.raises(jsonschema.ValidationError):
            validator(schema_dir, registry, "intervention.schema.json").validate(
                {
                    "id": "x",
                    "kind": "obliterate",
                    "selector": {"type": "lexical", "value": "not"},
                    "description": "d",
                    "deterministic": True,
                    "implementation": "i",
                }
            )
