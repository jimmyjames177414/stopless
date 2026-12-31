"""Scorer tests. Every scorer is versioned, because a silent scorer change re-writes history."""

from __future__ import annotations

import sys

import pytest

from stopless.scorers import ScorerError, available_scorers, build_scorer, split_command


class TestExactMatch:
    def test_strips_surrounding_whitespace(self) -> None:
        scorer = build_scorer("exact_match")
        assert scorer("  yes \n", "yes").passed

    def test_is_case_sensitive_on_purpose(self) -> None:
        """ "Yes." and "yes" are one answer to a human and two to a parser.

        Instruction ablation changes exactly that, so exact_match must notice.
        """
        scorer = build_scorer("exact_match")
        assert not scorer("Yes.", "yes").passed
        assert scorer("yes", "yes").score == 1.0

    def test_detail_records_both_sides(self) -> None:
        result = build_scorer("exact_match")("no", "yes")
        assert result.detail == {"expected": "yes", "got": "no"}

    def test_is_versioned(self) -> None:
        assert build_scorer("exact_match").name == "exact_match:v1"


class TestContains:
    def test_case_insensitive_substring(self) -> None:
        scorer = build_scorer("contains")
        assert scorer("The answer is YES, definitely.", "yes").passed
        assert not scorer("The answer is no.", "yes").passed


class TestNumericTolerance:
    def test_absolute_tolerance(self) -> None:
        scorer = build_scorer("numeric_tolerance", tolerance=0.05)
        assert scorer("about 3.02 units", "3.0").passed
        assert not scorer("about 3.2 units", "3.0").passed

    def test_relative_tolerance(self) -> None:
        scorer = build_scorer("numeric_tolerance", tolerance=0.1, relative=True)
        assert scorer("1050", "1000").passed
        assert not scorer("1200", "1000").passed

    def test_handles_thousands_separators_and_signs(self) -> None:
        scorer = build_scorer("numeric_tolerance")
        assert scorer("-1,234", "-1234").passed

    def test_no_number_in_the_response_fails_with_a_reason(self) -> None:
        result = build_scorer("numeric_tolerance")("I don't know", "3")
        assert not result.passed
        assert result.detail["reason"] == "no number found"

    def test_a_non_numeric_expected_value_is_a_configuration_error(self) -> None:
        with pytest.raises(ScorerError, match="not a number"):
            build_scorer("numeric_tolerance")("3", "three")

    def test_name_records_the_tolerance(self) -> None:
        assert "abs=0.05" in build_scorer("numeric_tolerance", tolerance=0.05).name


class TestJsonField:
    def test_reads_a_dotted_path(self) -> None:
        scorer = build_scorer("json_field", json_path="result.answer")
        assert scorer('{"result": {"answer": "yes"}}', "yes").passed

    def test_reads_a_list_index(self) -> None:
        scorer = build_scorer("json_field", json_path="items.1")
        assert scorer('{"items": ["a", "b"]}', "b").passed

    def test_strips_a_markdown_fence(self) -> None:
        scorer = build_scorer("json_field", json_path="answer")
        assert scorer('```json\n{"answer": "yes"}\n```', "yes").passed

    def test_finds_json_embedded_in_prose(self) -> None:
        scorer = build_scorer("json_field", json_path="answer")
        assert scorer('Sure! {"answer": "yes"} Hope that helps.', "yes").passed

    def test_missing_path_fails_with_a_reason(self) -> None:
        result = build_scorer("json_field", json_path="nope")('{"answer": "yes"}', "yes")
        assert not result.passed
        assert "missing" in result.detail["reason"]

    def test_no_json_at_all_fails_with_a_reason(self) -> None:
        result = build_scorer("json_field", json_path="answer")("just prose", "yes")
        assert result.detail["reason"] == "no JSON found"

    def test_requires_a_path(self) -> None:
        with pytest.raises(ScorerError, match="--json-field"):
            build_scorer("json_field")


class TestRegex:
    def test_expected_is_the_pattern(self) -> None:
        scorer = build_scorer("regex")
        assert scorer("the answer is 42", r"answer is \d+").passed
        assert not scorer("no digits here", r"\d+").passed

    def test_an_invalid_pattern_is_a_configuration_error(self) -> None:
        with pytest.raises(ScorerError, match="not a valid regex"):
            build_scorer("regex")("anything", "([unclosed")


def test_a_windows_path_in_a_script_command_keeps_its_backslashes() -> None:
    command = r"""C:\tools\python.exe -c 'print("ok")'"""
    assert split_command(command, windows=True) == [r"C:\tools\python.exe", "-c", 'print("ok")']


class TestScriptScorer:
    def test_exit_code_decides_pass_or_fail(self) -> None:
        passing = build_scorer(
            "script", script_command=f"{sys.executable} -c 'import sys; sys.exit(0)'"
        )
        failing = build_scorer(
            "script", script_command=f"{sys.executable} -c 'import sys; sys.exit(1)'"
        )
        assert passing("anything", "anything").passed
        assert not failing("anything", "anything").passed

    def test_stdout_can_supply_a_partial_score(self) -> None:
        scorer = build_scorer("script", script_command=f"{sys.executable} -c 'print(0.5)'")
        assert scorer("x", "y").score == 0.5

    def test_non_numeric_stdout_falls_back_to_the_exit_code(self) -> None:
        scorer = build_scorer("script", script_command=f"{sys.executable} -c 'print(\"ok\")'")
        assert scorer("x", "y").score == 1.0

    def test_a_missing_command_is_reported_clearly(self) -> None:
        scorer = build_scorer("script", script_command="stopless-no-such-program-exists")
        with pytest.raises(ScorerError, match="not found"):
            scorer("x", "y")

    def test_requires_a_command(self) -> None:
        """The command is a CLI flag and is never read from the corpus file.

        Sharing a corpus must never be able to execute code on someone else's machine.
        """
        with pytest.raises(ScorerError, match="--script-command"):
            build_scorer("script")


class TestRegistry:
    def test_the_six_declared_scorers_are_all_present(self) -> None:
        assert set(available_scorers()) == {
            "exact_match",
            "contains",
            "numeric_tolerance",
            "json_field",
            "regex",
            "script",
        }

    def test_no_llm_judge_in_v0_1(self) -> None:
        """Deliberate: a judge is itself sensitive to the words being ablated."""
        assert not any("judge" in name for name in available_scorers())

    def test_unknown_scorer_names_the_available_ones(self) -> None:
        with pytest.raises(ScorerError, match="Available"):
            build_scorer("vibes")

    def test_every_scorer_is_versioned(self) -> None:
        built = [
            build_scorer("exact_match"),
            build_scorer("contains"),
            build_scorer("numeric_tolerance"),
            build_scorer("json_field", json_path="a"),
            build_scorer("regex"),
            build_scorer("script", script_command="true"),
        ]
        assert all(":v" in scorer.name for scorer in built)
