"""CLI and report rendering, driven end to end through the offline cassettes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from stopless import __version__
from stopless.cache import ResponseCache
from stopless.cli import build_parser, main
from stopless.corpus import load_corpus
from stopless.providers.cassette import CassetteProvider
from stopless.report import (
    build_report,
    build_signal_map,
    load_report,
    render_markdown,
    render_terminal,
)
from stopless.runner import RunConfig, run
from stopless.scorers import build_scorer
from stopless.selectors import LexicalElement
from stopless.stopwords import load_stopword_list
from stopless.terminal import Palette, colour_enabled


def run_cli(argv: list[str]) -> int:
    return main([*argv, "--no-color"])


class TestParser:
    def test_the_four_documented_commands_exist(self) -> None:
        parser = build_parser()
        for command in ("analyze", "instructions", "report", "power"):
            assert parser.parse_args([command, *_minimal_args(command)]).command == command

    def test_version_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(["--version"])
        assert exit_info.value.code == 0
        assert __version__ in capsys.readouterr().out

    def test_no_command_prints_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main([]) == 2
        assert "usage:" in capsys.readouterr().out


def _minimal_args(command: str) -> list[str]:
    return {
        "analyze": ["corpus.jsonl"],
        "instructions": ["AGENTS.md", "--suite", "tasks.jsonl"],
        "report": ["results/"],
        "power": ["--items", "100"],
    }[command]


class TestPowerCommand:
    def test_prints_an_mde(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert run_cli(["power", "--items", "200", "--repeats", "5", "--baseline", "0.8"]) == 0
        output = capsys.readouterr().out
        assert "minimum detectable effect" in output
        assert "3.54pp" in output, "hand-computed in tests/test_stats.py"

    def test_a_windows_pipe_does_not_stop_the_output(self) -> None:
        """cp1252 has no arrow; the command once printed an error instead of the table."""
        done = subprocess.run(
            [sys.executable, "-m", "stopless", "power", "--items", "200", "--repeats", "5"],
            env={**os.environ, "PYTHONIOENCODING": "cp1252"},
            capture_output=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        assert b"3.54pp" in done.stdout

    def test_states_its_assumptions(self, capsys: pytest.CaptureFixture[str]) -> None:
        run_cli(["power", "--items", "100"])
        output = capsys.readouterr().out
        assert "assumed pairing rho" in output
        assert "sceptical" in output

    def test_shows_the_items_needed_for_a_target_effect(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        run_cli(["power", "--items", "100"])
        assert "items needed for a given effect" in capsys.readouterr().out

    def test_rejects_an_impossible_design(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert run_cli(["power", "--items", "1"]) == 1
        assert "at least 2 items" in capsys.readouterr().err


class TestAnalyzeCommand:
    def test_dry_run_makes_no_calls_and_reports_the_grid(
        self, negation_qa_dir: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = run_cli(
            [
                "analyze",
                str(negation_qa_dir / "prompts.jsonl"),
                "--provider",
                "mock",
                "--words",
                "not,please",
                "--items",
                "20",
                "--repeats",
                "3",
                "--dry-run",
                "--no-cache",
            ]
        )
        assert code == 0
        output = capsys.readouterr().out
        assert "DRY RUN — nothing was sent" in output
        assert "model calls" in output
        assert "estimated prompt tokens" in output

    def test_full_offline_run_writes_the_cxs_directory(
        self, negation_qa_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out = tmp_path / "results"
        code = run_cli(
            [
                "analyze",
                str(negation_qa_dir / "prompts.jsonl"),
                "--cassette",
                str(negation_qa_dir / "cassette.json"),
                "--words",
                "not,please",
                "--items",
                "80",
                "--repeats",
                "5",
                "--resamples",
                "500",
                "--out",
                str(out),
                "--no-cache",
                "--quiet",
            ]
        )
        assert code == 0
        output = capsys.readouterr().out
        assert "ANTI-STOPWORDS" in output
        assert "results written to" in output
        assert (out / "signal-map.json").is_file()

    def test_requires_something_to_ablate(self, negation_qa_dir: Path) -> None:
        with pytest.raises(SystemExit, match="nothing to ablate"):
            run_cli(["analyze", str(negation_qa_dir / "prompts.jsonl"), "--provider", "mock"])

    def test_a_missing_corpus_is_reported_not_traced(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run_cli(["analyze", str(tmp_path / "nope.jsonl"), "--words", "not"]) == 1
        assert "not found" in capsys.readouterr().err

    def test_max_calls_exits_with_the_budget_code(
        self, negation_qa_dir: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = run_cli(
            [
                "analyze",
                str(negation_qa_dir / "prompts.jsonl"),
                "--provider",
                "mock",
                "--words",
                "not",
                "--max-calls",
                "3",
                "--no-cache",
                "--quiet",
            ]
        )
        assert code == 3
        assert "budget stop" in capsys.readouterr().err

    def test_a_live_provider_needs_a_model_name(
        self, negation_qa_dir: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run_cli(["analyze", str(negation_qa_dir / "prompts.jsonl"), "--words", "not"]) == 1
        assert "--model is required" in capsys.readouterr().err

    def test_unknown_lexical_class_is_reported(
        self, negation_qa_dir: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert (
            run_cli(
                [
                    "analyze",
                    str(negation_qa_dir / "prompts.jsonl"),
                    "--provider",
                    "mock",
                    "--classes",
                    "klingon",
                ]
            )
            == 1
        )
        assert "Available" in capsys.readouterr().err


class TestInstructionsCommand:
    def test_offline_instruction_ablation(
        self, instruction_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out = tmp_path / "results"
        code = run_cli(
            [
                "instructions",
                str(instruction_dir / "AGENTS.example.md"),
                "--suite",
                str(instruction_dir / "tasks.jsonl"),
                "--cassette",
                str(instruction_dir / "cassette.json"),
                "--repeats",
                "5",
                "--resamples",
                "500",
                "--out",
                str(out),
                "--no-cache",
                "--quiet",
            ]
        )
        assert code == 0
        output = capsys.readouterr().out
        assert "MUST KEEP" in output
        assert "lowercase" in output, "the report names the line, not just its index"

        signal_map = json.loads((out / "signal-map.json").read_text(encoding="utf-8"))
        must_keep = signal_map["bands"]["must-keep"]
        assert any("line[" in element for element in must_keep)

    def test_a_missing_instruction_file_is_reported(self, instruction_dir: Path, tmp_path) -> None:
        with pytest.raises(SystemExit, match="instruction file not found"):
            run_cli(
                [
                    "instructions",
                    str(tmp_path / "absent.md"),
                    "--suite",
                    str(instruction_dir / "tasks.jsonl"),
                ]
            )

    def test_a_file_with_no_ablatable_units_is_reported(self, instruction_dir, tmp_path) -> None:
        empty = tmp_path / "empty.md"
        empty.write_text("\n\n", encoding="utf-8")
        with pytest.raises(SystemExit, match="no ablatable elements"):
            run_cli(
                [
                    "instructions",
                    str(empty),
                    "--suite",
                    str(instruction_dir / "tasks.jsonl"),
                    "--units",
                    "line",
                ]
            )


class TestReportCommand:
    @pytest.fixture
    def finished_run(self, negation_qa_dir: Path, tmp_path: Path) -> Path:
        out = tmp_path / "results"
        run_cli(
            [
                "analyze",
                str(negation_qa_dir / "prompts.jsonl"),
                "--cassette",
                str(negation_qa_dir / "cassette.json"),
                "--words",
                "not,please",
                "--items",
                "80",
                "--repeats",
                "5",
                "--resamples",
                "500",
                "--out",
                str(out),
                "--no-cache",
                "--quiet",
            ]
        )
        return out

    def test_re_renders_without_calling_anything(
        self, finished_run: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        capsys.readouterr()
        assert run_cli(["report", str(finished_run)]) == 0
        assert "ANTI-STOPWORDS" in capsys.readouterr().out

    def test_markdown_mode(self, finished_run: Path, capsys: pytest.CaptureFixture[str]) -> None:
        capsys.readouterr()
        assert run_cli(["report", str(finished_run), "--markdown"]) == 0
        output = capsys.readouterr().out
        assert output.startswith("# Stopless run")
        assert "| element | band |" in output

    def test_a_directory_without_a_report_is_reported(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run_cli(["report", str(tmp_path)]) == 1
        assert "no report.json" in capsys.readouterr().err

    def test_load_report_rejects_a_foreign_json_file(self, tmp_path: Path) -> None:
        path = tmp_path / "report.json"
        path.write_text('{"not": "ours"}', encoding="utf-8")
        with pytest.raises(ValueError, match="not a Stopless report"):
            load_report(tmp_path)


@pytest.fixture(scope="module")
def report(negation_qa_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """One real offline run, shared by every report-content assertion below."""
    provider = CassetteProvider.load(negation_qa_dir / "cassette.json")
    result = run(
        RunConfig(
            corpus=load_corpus(negation_qa_dir / "prompts.jsonl").head(80),
            elements=[
                LexicalElement("not"),
                LexicalElement("please"),
                LexicalElement("zebra"),
            ],
            provider=provider,
            scorer=build_scorer("exact_match"),
            out_dir=tmp_path_factory.mktemp("r"),
            repeats=5,
            resamples=500,
            cache=ResponseCache(enabled=False),
            stopword_list=load_stopword_list(),
        )
    )
    return build_report(result, command="analyze", provenance=provider.provenance())


class TestReportContent:
    def test_every_measured_element_carries_its_interval(self, report: dict) -> None:
        """Rule 7: never round a CI away."""
        for element in report["elements"]:
            if "band" in element:
                assert len(element["ci_pp"]) == 2
                assert element["ci_pp"][0] <= element["ci_pp"][1]

    def test_both_raw_and_holm_p_values_are_reported_and_distinguishable(
        self, report: dict
    ) -> None:
        measured = [e for e in report["elements"] if "band" in e]
        assert all(e["p_value"] is not None and e["p_holm"] is not None for e in measured)
        assert all(e["p_holm"] >= e["p_value"] for e in measured)

    def test_n_and_repeats_sit_next_to_every_number(self, report: dict) -> None:
        """Rule 4: state N."""
        for element in report["elements"]:
            if "band" in element:
                assert element["n_items"] >= 1
                assert element["repeats"] >= 1

    def test_an_mde_is_reported_so_nulls_are_interpretable(self, report: dict) -> None:
        assert report["statistics"]["median_observed_mde_pp"] is not None

    def test_an_absent_element_is_listed_as_skipped_not_scored_zero(self, report: dict) -> None:
        zebra = next(e for e in report["elements"] if e["element"] == "lexical:zebra")
        assert "band" not in zebra
        assert "not present" in zebra["skipped_reason"]

    def test_the_token_delta_source_is_always_stated(self, report: dict) -> None:
        assert all(
            e["token_delta_source"] in {"estimated", "provider_usage"} for e in report["elements"]
        )

    def test_caveats_travel_with_the_report(self, report: dict) -> None:
        joined = " ".join(report["caveats"])
        assert "length" in joined
        assert "do not transfer" in joined
        assert "reference stopword list" in joined

    def test_signal_map_carries_its_own_caveats(self, report: dict) -> None:
        """The artifact is meant to be committed and quoted; it must not shed its warnings."""
        signal_map = build_signal_map(report)
        assert signal_map["caveats"] == report["caveats"]
        assert signal_map["reference_stopword_list"]["name"] == "en_nltk"
        assert signal_map["task"]["dataset_sha256"]

    def test_signal_map_bands_cover_every_measured_element(self, report: dict) -> None:
        signal_map = build_signal_map(report)
        banded = {name for names in signal_map["bands"].values() for name in names}
        measured = {e["element"] for e in report["elements"] if "band" in e}
        assert banded == measured

    def test_terminal_output_names_the_reference_list(self, report: dict) -> None:
        rendered = render_terminal(report, Palette(False))
        assert "en_nltk" in rendered
        assert "198 words" in rendered

    def test_terminal_output_names_a_finding_that_is_not_significant(self, report: dict) -> None:
        """Five notes can put a word under ANTI-STOPWORDS with a corrected p of 0.50."""
        assert "not significant" not in render_terminal(report, Palette(False))
        elements = [dict(e) for e in report["elements"]]
        word = next(e for e in elements if e["element"] == "lexical:not")
        assert word["band"] == "anti-stopword"
        word["p_holm"] = 0.5
        rendered = render_terminal({**report, "elements": elements}, Palette(False))
        assert "not significant (p Holm, 0.05 or more): not 0.50." in rendered
        assert "few items" not in rendered, "with few resamples the items are not the reason"

    def test_one_repeat_is_not_one_repeats(self, report: dict) -> None:
        once = {**report, "repeats": 1}
        assert " · 1 repeat · " in render_terminal(once, Palette(False))
        assert " × 1 repeat, " in render_markdown(once)

    def test_a_run_from_the_cache_does_not_credit_the_provider_with_zero_tokens(
        self, report: dict
    ) -> None:
        tokens = {"prompt": 0, "completion": 0, "source": "provider_usage"}
        rendered = render_terminal({**report, "model_calls": 0, "tokens": tokens}, Palette(False))
        assert "prompt tokens 0 (nothing was sent)" in rendered

    def test_terminal_output_states_the_provenance_of_a_replay(self, report: dict) -> None:
        assert "synthetic/mock provider" in render_terminal(report, Palette(False))

    def test_markdown_explains_how_to_read_the_effect_sign(self, report: dict) -> None:
        rendered = render_markdown(report)
        assert "ablated − control" in rendered
        assert "never the point estimate" in rendered

    def test_plain_rendering_contains_no_escape_codes(self, report: dict) -> None:
        assert "\033[" not in render_terminal(report, Palette(False))

    def test_coloured_rendering_does(self, report: dict) -> None:
        assert "\033[" in render_terminal(report, Palette(True))


class TestColourDetection:
    def test_no_color_env_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NO_COLOR", "1")
        assert not colour_enabled()

    def test_explicit_off_wins_over_force(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FORCE_COLOR", "1")
        assert not colour_enabled(force_off=True)

    def test_a_non_tty_stream_disables_colour(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.delenv("FORCE_COLOR", raising=False)

        class NotATty:
            def isatty(self) -> bool:
                return False

        assert not colour_enabled(stream=NotATty())


class TestResultsAreSafeToShare:
    def test_no_result_file_holds_the_home_folder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """signal-map.json is meant to be committed; the home folder names the account."""
        home = tmp_path / "home" / "somebody"
        project, elsewhere = home / "project", home / "elsewhere"
        project.mkdir(parents=True)
        elsewhere.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        monkeypatch.chdir(project)
        row = (
            '{"id": "%d", "prompt": "Context: It is not open.\\nQuestion: open?", "expected": "no"}'
        )
        corpus = elsewhere / "prompts.jsonl"
        corpus.write_text("\n".join(row % n for n in range(3)), encoding="utf-8")
        words = elsewhere / "words.txt"
        words.write_text("not\n", encoding="utf-8")
        script = elsewhere / "score.py"
        script.write_text("print(1, __file__)", encoding="utf-8")
        # as_posix: shlex would eat the backslashes of a Windows path.
        command = f"{Path(sys.executable).as_posix()} {script.as_posix()}"
        out = project / "results"
        argv = ["analyze", str(corpus), "--provider", "mock", "--words", "not", "--quiet"]
        argv += ["--stopword-list", str(words), "--scorer", "script", "--script-command", command]
        assert run_cli([*argv, "--no-cache", "--resamples", "50", "--out", str(out)]) == 0

        written = {p.name: p.read_text(encoding="utf-8") for p in out.iterdir()}
        assert len(written) == 7
        assert [name for name, text in written.items() if "somebody" in text] == []
        signal_map = json.loads(written["signal-map.json"])
        assert signal_map["reference_stopword_list"]["source"] == "words.txt"
        assert json.loads(written["manifest.json"])["dataset"]["source"] == "prompts.jsonl"

    def test_a_corpus_below_the_working_folder_keeps_its_relative_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data").mkdir()
        corpus = tmp_path / "data" / "prompts.jsonl"
        corpus.write_text('{"id": "1", "prompt": "Open?", "expected": "no"}', encoding="utf-8")
        assert load_corpus(corpus).to_dataset_record()["source"] == "data/prompts.jsonl"
