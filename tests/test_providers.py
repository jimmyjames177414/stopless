"""Provider tests. Nothing here opens a socket."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stopless.providers import (
    API_KEY_ENV_VARS,
    CassetteMiss,
    CassetteProvider,
    MockProvider,
    OpenAICompatibleProvider,
    ProviderError,
    RecordingProvider,
    fingerprint,
    resolve_api_key,
    write_cassette,
)
from stopless.providers.openai_compatible import _parse_completion


def ask(model: MockProvider, question: str, context: str = "A widget is a tool.") -> str:
    prompt = f"Context: {context}\nQuestion: {question}"
    return model.complete(prompt, None, 0).text


class TestMockProviderIsARealToyModel:
    """The mock is the planted ground truth, so its behaviour is pinned here."""

    def test_entailed_question_answers_yes(self) -> None:
        assert ask(MockProvider(), "Is a widget a tool?") == "yes"

    def test_unentailed_question_answers_no(self) -> None:
        assert ask(MockProvider(), "Is a widget a plant?") == "no"

    def test_negation_flips_the_answer(self) -> None:
        assert ask(MockProvider(), "Is a widget not a tool?") == "no"
        assert ask(MockProvider(), "Is a widget not a plant?") == "yes"

    def test_removing_the_negation_flips_it_back(self) -> None:
        """This dependency is what the end-to-end planted-ground-truth test measures."""
        model = MockProvider()
        assert ask(model, "Is a widget not a tool?") == "no"
        assert ask(model, "Is a widget a tool?") == "yes"

    def test_double_negation_cancels(self) -> None:
        assert ask(MockProvider(), "Is a widget not a tool?", "A widget is not a tool.") == "yes"

    def test_contracted_negation_counts(self) -> None:
        model = MockProvider()
        assert (
            model.answer("Context: A widget is a tool.\nQuestion: Isn't a widget a tool?") is False
        )

    def test_ignored_words_do_not_change_the_answer(self) -> None:
        model = MockProvider()
        plain = ask(model, "Is a widget a tool?")
        decorated = ask(model, "Please, actually, is a widget generally a tool?")
        assert plain == decorated == "yes"

    def test_articles_do_not_change_the_answer(self) -> None:
        model = MockProvider()
        assert ask(model, "Is widget tool?") == ask(model, "Is a widget a tool?")


class TestMockDirectives:
    def test_no_system_prompt_means_defaults_on(self) -> None:
        model = MockProvider()
        assert model.complete("Context: A widget is a tool.\nQuestion: Is it a tool?", None, 0).text

    def test_an_empty_system_prompt_is_not_the_same_as_no_system_prompt(self) -> None:
        """Otherwise ablating an agent's whole instruction file would look free."""
        model = MockProvider()
        prompt = "Context: A widget is a tool.\nQuestion: Is a widget a tool?"
        assert model.complete(prompt, None, 0).text == "yes"
        stripped = model.complete(prompt, "", 0).text
        assert stripped != "yes"
        assert stripped.startswith("Yes.")

    def test_lowercase_directive_controls_formatting(self) -> None:
        model = MockProvider()
        prompt = "Context: A widget is a tool.\nQuestion: Is a widget a tool?"
        assert (
            model.complete(prompt, "Answer in lowercase. Single word. Handle negation.", 0).text
            == "yes"
        )
        assert model.complete(prompt, "Single word. Handle negation.", 0).text == "Yes."

    def test_single_word_directive_controls_the_explanation(self) -> None:
        model = MockProvider()
        prompt = "Context: A widget is a tool.\nQuestion: Is a widget a tool?"
        verbose = model.complete(prompt, "Answer in lowercase. Handle negation.", 0).text
        assert verbose.startswith("yes ")
        assert "comparing the question" in verbose

    def test_negation_directive_controls_negation_handling(self) -> None:
        model = MockProvider()
        prompt = "Context: A widget is a tool.\nQuestion: Is a widget not a tool?"
        with_rule = model.complete(prompt, "lowercase. single word. resolve negation.", 0).text
        without_rule = model.complete(prompt, "lowercase. single word.", 0).text
        assert with_rule == "no"
        assert without_rule == "yes"


class TestMockNoise:
    def test_no_noise_is_perfectly_repeatable(self) -> None:
        model = MockProvider(noise=0.0)
        prompt = "Context: A widget is a tool.\nQuestion: Is a widget a tool?"
        assert len({model.complete(prompt, None, r).text for r in range(10)}) == 1

    def test_noise_varies_across_repeats_but_is_seeded(self) -> None:
        prompt = "Context: A widget is a tool.\nQuestion: Is a widget a tool?"
        first = [MockProvider(noise=0.5, seed=5).complete(prompt, None, r).text for r in range(20)]
        again = [MockProvider(noise=0.5, seed=5).complete(prompt, None, r).text for r in range(20)]
        assert first == again
        assert len(set(first)) == 2, "noise must actually vary the answer across repeats"

    def test_noise_responds_to_the_system_prompt(self) -> None:
        """Keying only on the user turn would give instruction ablation fake zero variance."""
        model = MockProvider(noise=0.5, seed=5)
        prompt = "Context: A widget is a tool.\nQuestion: Is a widget a tool?"
        a = [model.complete(prompt, "lowercase single word negation A", r).text for r in range(12)]
        b = [model.complete(prompt, "lowercase single word negation B", r).text for r in range(12)]
        assert a != b

    def test_descriptor_records_the_noise_and_seed(self) -> None:
        descriptor = MockProvider(noise=0.02, seed=11).descriptor()
        assert descriptor.provider == "mock"
        assert descriptor.params["noise"] == 0.02
        assert descriptor.params["seed"] == 11
        assert descriptor.params["temperature"] == 0.0


class TestCassette:
    def test_round_trip(self, tmp_path: Path) -> None:
        model = MockProvider()
        identity = model.descriptor().cache_identity()
        prompt = "Context: A widget is a tool.\nQuestion: Is a widget a tool?"
        entries = {
            fingerprint(identity, None, prompt, 0): {
                "text": "yes",
                "prompt_tokens": None,
                "completion_tokens": None,
            }
        }
        path = write_cassette(
            tmp_path / "c.json",
            entries,
            identity=identity,
            model=model.model,
            recorded_by="test",
            real_model=False,
            note="synthetic",
        )
        cassette = CassetteProvider.load(path)
        assert cassette.complete(prompt, None, 0).text == "yes"

    def test_a_miss_is_an_error_not_a_silent_fallback(self, tmp_path: Path) -> None:
        path = write_cassette(
            tmp_path / "c.json",
            {},
            identity="x",
            model="m",
            recorded_by="test",
            real_model=False,
            note="synthetic",
        )
        with pytest.raises(CassetteMiss, match="no recording"):
            CassetteProvider.load(path).complete("unrecorded", None, 0)

    def test_provenance_states_whether_a_real_model_produced_the_responses(
        self, tmp_path: Path
    ) -> None:
        """SHARED-FOUNDATION D3: a fixture must never be presented as a measurement."""
        synthetic = write_cassette(
            tmp_path / "s.json",
            {},
            identity="x",
            model="m",
            recorded_by="build.py",
            real_model=False,
            note="n",
        )
        assert "synthetic/mock provider" in CassetteProvider.load(synthetic).provenance()

        real = write_cassette(
            tmp_path / "r.json",
            {},
            identity="x",
            model="m",
            recorded_by="a live run",
            real_model=True,
            note="n",
        )
        assert "real model endpoint" in CassetteProvider.load(real).provenance()

    def test_the_shipped_demo_cassettes_declare_themselves_synthetic(
        self, negation_qa_dir: Path, instruction_dir: Path
    ) -> None:
        for path in (negation_qa_dir / "cassette.json", instruction_dir / "cassette.json"):
            meta = json.loads(path.read_text(encoding="utf-8"))["_meta"]
            assert meta["real_model"] is False
            assert "SYNTHETIC" in meta["note"]

    def test_a_non_cassette_file_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "nope.json"
        path.write_text('{"hello": 1}', encoding="utf-8")
        with pytest.raises(ProviderError, match="not a Stopless cassette"):
            CassetteProvider.load(path)

    def test_a_missing_file_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ProviderError, match="cassette not found"):
            CassetteProvider.load(tmp_path / "absent.json")


class TestRecordingProvider:
    def test_records_what_it_forwards(self) -> None:
        recorder = RecordingProvider(inner=MockProvider())
        prompt = "Context: A widget is a tool.\nQuestion: Is a widget a tool?"
        answer = recorder.complete(prompt, None, 0).text
        assert len(recorder.entries) == 1
        assert next(iter(recorder.entries.values()))["text"] == answer


class TestFingerprint:
    def test_repeat_index_changes_the_key(self) -> None:
        """The bug this prevents: all repeats served one cached response, CIs collapse."""
        assert fingerprint("id", None, "p", 0) != fingerprint("id", None, "p", 1)

    def test_system_prompt_changes_the_key(self) -> None:
        assert fingerprint("id", "a", "p", 0) != fingerprint("id", "b", "p", 0)

    def test_identity_changes_the_key(self) -> None:
        assert fingerprint("a", None, "p", 0) != fingerprint("b", None, "p", 0)

    def test_is_stable(self) -> None:
        assert fingerprint("id", "s", "p", 2) == fingerprint("id", "s", "p", 2)


class TestOpenAICompatible:
    def test_endpoint_is_derived_from_the_base_url(self) -> None:
        provider = OpenAICompatibleProvider(model="m", base_url="http://localhost:11434/v1/")
        assert provider.endpoint == "http://localhost:11434/v1/chat/completions"

    def test_descriptor_records_every_parameter(self) -> None:
        descriptor = OpenAICompatibleProvider(model="m", temperature=0.7, seed=3).descriptor()
        assert descriptor.params["temperature"] == 0.7
        assert descriptor.params["seed"] == 3
        assert descriptor.provider == "openai-compatible"

    def test_the_api_key_never_appears_in_the_descriptor(self) -> None:
        """Keys are never logged, cached, key-material for a hash, or written to results."""
        descriptor = OpenAICompatibleProvider(model="m", api_key="sk-secret-value").descriptor()
        rendered = json.dumps(descriptor.to_json()) + descriptor.cache_identity()
        assert "sk-secret-value" not in rendered

    def test_key_resolution_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in API_KEY_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        assert resolve_api_key() is None
        monkeypatch.setenv("OPENAI_API_KEY", "from-openai")
        assert resolve_api_key() == "from-openai"
        monkeypatch.setenv("STOPLESS_API_KEY", "from-stopless")
        assert resolve_api_key() == "from-stopless"
        assert resolve_api_key("explicit") == "explicit"

    def test_a_system_prompt_becomes_a_system_message(self) -> None:
        body = OpenAICompatibleProvider(model="m")._body("hello", "be brief")
        assert body["messages"] == [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
        ]

    def test_an_empty_system_prompt_is_omitted(self) -> None:
        body = OpenAICompatibleProvider(model="m")._body("hello", "   ")
        assert [message["role"] for message in body["messages"]] == ["user"]

    def test_a_null_seed_is_not_sent(self) -> None:
        assert "seed" not in OpenAICompatibleProvider(model="m", seed=None)._body("hi", None)

    def test_parses_a_standard_response(self) -> None:
        completion = _parse_completion(
            {
                "choices": [{"message": {"content": "yes"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 1},
            }
        )
        assert completion.text == "yes"
        assert completion.prompt_tokens == 12

    def test_an_empty_choices_list_is_an_error(self) -> None:
        with pytest.raises(ProviderError, match="no choices"):
            _parse_completion({"choices": []})
