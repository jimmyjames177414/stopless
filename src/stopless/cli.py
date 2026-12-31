"""``stopless`` command line.

Four commands:

``analyze``       ablate elements of a prompt corpus and score the effect
``instructions``  ablate an agent instruction file (CLAUDE.md, AGENTS.md, a system prompt)
                  line-by-line against a real task suite
``report``        re-render a finished run without re-calling anything
``power``         what a run of a given size could detect, *before* you spend money

``argparse`` from the standard library, deliberately: ``uvx stopless`` should not install a
CLI framework to parse fifteen flags.
"""

from __future__ import annotations

import argparse
import io
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from stopless import __version__
from stopless.ablate import DEFAULT_MASK_TOKEN
from stopless.cache import ResponseCache, default_cache_dir
from stopless.classify import Thresholds
from stopless.corpus import CorpusError, load_corpus
from stopless.providers.base import Provider, ProviderError
from stopless.providers.cassette import CassetteProvider, RecordingProvider, write_cassette
from stopless.providers.mock import MockProvider
from stopless.providers.openai_compatible import OpenAICompatibleProvider
from stopless.report import (
    build_report,
    load_report,
    render_markdown,
    render_power,
    render_terminal,
    write_results,
)
from stopless.runner import BudgetExceeded, RunConfig, dry_run_summary, run, stderr_progress
from stopless.scorers import ScorerError, available_scorers, build_scorer
from stopless.selectors import (
    STRUCTURAL_UNITS,
    Element,
    LexicalClassElement,
    LexicalClassError,
    LexicalElement,
    available_classes,
    class_member_elements,
    expand_structural_elements,
    load_class,
    parse_element_spec,
)
from stopless.stats import DEFAULT_ALPHA, DEFAULT_POWER, DEFAULT_RESAMPLES, StatsError
from stopless.stopwords import DEFAULT_LIST, load_stopword_list
from stopless.terminal import Palette, colour_enabled

__all__ = ["build_parser", "main"]

_INSTRUCTION_UNITS = ("line", "bullet", "heading", "section")


def _split(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _add_provider_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("provider")
    group.add_argument(
        "--provider",
        choices=("openai-compatible", "mock", "cassette"),
        default="openai-compatible",
        help="openai-compatible covers Ollama, vLLM, LM Studio, llama.cpp, OpenRouter, "
        "Together, Groq, DeepSeek and OpenAI (default: %(default)s)",
    )
    group.add_argument("--model", default="", help="model name passed to the endpoint")
    group.add_argument(
        "--base-url",
        default="http://localhost:11434/v1",
        help="OpenAI-compatible base URL (default: %(default)s, i.e. a local Ollama)",
    )
    group.add_argument(
        "--api-key",
        default=None,
        help="API key. Prefer STOPLESS_API_KEY or OPENAI_API_KEY; keys are never logged, "
        "cached or written to results.",
    )
    group.add_argument("--temperature", type=float, default=0.0)
    group.add_argument("--top-p", type=float, default=1.0)
    group.add_argument("--max-tokens", type=int, default=512)
    group.add_argument(
        "--model-seed",
        type=int,
        default=None,
        help="seed sent to the provider. Many providers ignore it; the manifest records "
        "whether determinism was actually observed rather than assumed.",
    )
    group.add_argument("--timeout", type=float, default=120.0)
    group.add_argument("--cassette", default=None, help="replay recorded responses from this file")
    group.add_argument(
        "--record-cassette",
        default=None,
        help="record every response to this file so the run can be replayed offline",
    )
    group.add_argument(
        "--mock-noise",
        type=float,
        default=0.0,
        help="answer-flip probability for --provider mock (deterministic, seeded)",
    )


def _add_design_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("experiment design")
    group.add_argument(
        "--repeats", type=int, default=3, help="repeats per arm (default: %(default)s)"
    )
    group.add_argument("--items", type=int, default=None, help="use only the first N items")
    group.add_argument("--seed", type=int, default=7, help="seed for bootstrap and permutation")
    group.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    group.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    group.add_argument("--power", type=float, default=DEFAULT_POWER)
    group.add_argument(
        "--ablation-mode",
        choices=("delete", "mask"),
        default="delete",
        help="delete removes the element; mask replaces it with a neutral placeholder to "
        "partly control for length (default: %(default)s)",
    )
    group.add_argument("--mask-token", default=DEFAULT_MASK_TOKEN)
    group.add_argument(
        "--scope",
        choices=("affected", "all"),
        default="affected",
        help="'affected' pairs only over items where the element actually occurs, which is "
        "what stops a rare word's effect being diluted towards zero (default: %(default)s)",
    )
    group.add_argument("--safe-pp", type=float, default=1.0, help="±pp that counts as no effect")
    group.add_argument(
        "--material-pp", type=float, default=3.0, help="pp that counts as a real effect"
    )
    group.add_argument(
        "--wide-pp",
        type=float,
        default=6.0,
        help="CI width above which advice says 'widen the run'",
    )
    group.add_argument(
        "--stopword-list",
        default=DEFAULT_LIST,
        help="bundled list name or a path; defines the anti-stopword intersection "
        "(default: %(default)s)",
    )


def _add_scorer_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("scoring")
    group.add_argument("--scorer", default="exact_match", choices=available_scorers())
    group.add_argument("--tolerance", type=float, default=1e-6)
    group.add_argument(
        "--relative", action="store_true", help="numeric_tolerance: relative not absolute"
    )
    group.add_argument("--json-field", default=None, help="json_field: dotted path to compare")
    group.add_argument(
        "--script-command",
        default=None,
        help="script scorer: a command you supply. Never read from the corpus file — see SECURITY.md.",
    )


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("output and budget")
    group.add_argument("--out", default=None, help="results directory (CXS layout)")
    group.add_argument("--experiment-id", default="", help="fix the run id for a reproducible demo")
    group.add_argument("--cache-dir", default=None, help=f"default: {default_cache_dir()}")
    group.add_argument("--no-cache", action="store_true")
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="print the grid size and exact model-call count, then exit without calling anything",
    )
    group.add_argument("--max-calls", type=int, default=None, help="hard stop after N model calls")
    group.add_argument("--no-color", action="store_true")
    group.add_argument("--quiet", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stopless",
        description=(
            "Measure which parts of a prompt your model actually needs, by deleting them "
            "and scoring what breaks."
        ),
    )
    parser.add_argument("--version", action="version", version=f"stopless {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    analyze = subparsers.add_parser(
        "analyze",
        help="ablate elements of a prompt corpus and measure the effect on task score",
    )
    analyze.add_argument("corpus", help="JSONL of {id, prompt, expected}")
    analyze.add_argument("--system", default=None, help="file holding a shared system prompt")
    analyze.add_argument("--words", default=None, help="comma-separated words or phrases to ablate")
    analyze.add_argument(
        "--classes",
        default=None,
        help=f"comma-separated lexical classes, expanded to one element per member. "
        f"Available: {', '.join(available_classes()) if _classes_available() else 'see data/lexical_classes/'}",
    )
    analyze.add_argument(
        "--class-aggregate",
        action="store_true",
        help="also measure each named class as a single whole-class intervention",
    )
    analyze.add_argument(
        "--elements",
        default=None,
        help="comma-separated raw element specs, e.g. 'lexical:not,structural:sentence[0]'",
    )
    _add_provider_args(analyze)
    _add_design_args(analyze)
    _add_scorer_args(analyze)
    _add_output_args(analyze)

    instructions = subparsers.add_parser(
        "instructions",
        help="ablate an agent instruction file line by line against a real task suite",
    )
    instructions.add_argument("file", help="CLAUDE.md / AGENTS.md / system prompt to ablate")
    instructions.add_argument(
        "--suite", required=True, help="JSONL task suite of {id, prompt, expected}"
    )
    instructions.add_argument(
        "--units",
        default=",".join(_INSTRUCTION_UNITS),
        help=f"structural units to ablate. Available: {', '.join(STRUCTURAL_UNITS)} "
        "(default: %(default)s)",
    )
    instructions.add_argument("--words", default=None, help="also ablate these words in the file")
    instructions.add_argument("--classes", default=None, help="also ablate these lexical classes")
    _add_provider_args(instructions)
    _add_design_args(instructions)
    _add_scorer_args(instructions)
    _add_output_args(instructions)

    report = subparsers.add_parser("report", help="re-render a finished run, no model calls")
    report.add_argument("directory", help="a results directory containing report.json")
    report.add_argument(
        "--markdown", action="store_true", help="print report.md instead of the map"
    )
    report.add_argument("--no-color", action="store_true")

    power = subparsers.add_parser("power", help="what a run this size could detect, before you pay")
    power.add_argument("--items", type=int, required=True)
    power.add_argument("--repeats", type=int, default=1)
    power.add_argument("--baseline", type=float, default=0.8, help="assumed control accuracy")
    power.add_argument(
        "--rho",
        type=float,
        default=0.5,
        help="assumed within-item correlation between arms. Raising it shrinks the MDE, so "
        "it is the assumption to be sceptical of (default: %(default)s)",
    )
    power.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    power.add_argument("--power", type=float, default=DEFAULT_POWER)
    power.add_argument("--no-color", action="store_true")

    return parser


def _classes_available() -> bool:
    try:
        available_classes()
    except OSError:
        return False
    return True


def _build_provider(args: argparse.Namespace) -> tuple[Provider, str, bool]:
    """Returns ``(provider, provenance line, responses came from a real model)``."""
    if args.cassette:
        cassette = CassetteProvider.load(args.cassette)
        return cassette, cassette.provenance(), bool(cassette.meta.get("real_model"))
    if args.provider == "cassette":
        raise ProviderError("--provider cassette requires --cassette <file>")
    if args.provider == "mock":
        provider = MockProvider(noise=args.mock_noise, seed=args.seed)
        return (
            provider,
            "responses generated by the bundled deterministic MockProvider — a toy model, "
            "not a real one",
            False,
        )
    if not args.model:
        raise ProviderError("--model is required for --provider openai-compatible")
    live = OpenAICompatibleProvider(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.model_seed,
        timeout=args.timeout,
    )
    return live, f"live responses from {args.base_url} ({args.model})", True


def _dedupe_by_span(elements: list[Element], text: str) -> list[Element]:
    """Drop elements that remove exactly the same span of the target document.

    ``--units line,bullet`` will produce two names for the same deletion whenever a line is
    a bullet. Measuring it twice does not make it truer; it just inflates the multiplicity
    correction and clutters the table.
    """
    seen: set[tuple[tuple[int, int], ...]] = set()
    kept: list[Element] = []
    for element in elements:
        signature = tuple((s.start, s.end) for s in element.spans(text))
        if not signature:
            kept.append(element)
            continue
        if signature in seen:
            continue
        seen.add(signature)
        kept.append(element)
    return kept


def _collect_elements(args: argparse.Namespace) -> list[Element]:
    elements: list[Element] = []
    for word in _split(getattr(args, "words", None)):
        elements.append(LexicalElement(word))
    for name in _split(getattr(args, "classes", None)):
        lexical_class = load_class(name)
        elements.extend(class_member_elements(lexical_class))
        if getattr(args, "class_aggregate", False):
            elements.append(LexicalClassElement(lexical_class))
    for spec in _split(getattr(args, "elements", None)):
        elements.append(parse_element_spec(spec))
    return elements


def _make_config(
    args: argparse.Namespace,
    corpus: Any,
    elements: list[Element],
    provider: Provider,
    system: str | None,
    target: str,
) -> RunConfig:
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else default_cache_dir()
    return RunConfig(
        corpus=corpus,
        elements=elements,
        provider=provider,
        scorer=build_scorer(
            args.scorer,
            tolerance=args.tolerance,
            relative=args.relative,
            json_path=args.json_field,
            script_command=args.script_command,
        ),
        out_dir=Path(args.out).expanduser() if args.out else Path("results"),
        system=system,
        repeats=args.repeats,
        ablation_mode=args.ablation_mode,
        ablation_target=target,  # type: ignore[arg-type]
        mask_token=args.mask_token,
        scope=args.scope,
        seed=args.seed,
        max_calls=args.max_calls,
        cache=ResponseCache(directory=cache_dir, enabled=not args.no_cache),
        stopword_list=load_stopword_list(args.stopword_list),
        thresholds=Thresholds(
            safe_pp=args.safe_pp, material_pp=args.material_pp, wide_pp=args.wide_pp
        ),
        resamples=args.resamples,
        alpha=args.alpha,
        power=args.power,
        experiment_id=args.experiment_id,
        progress=None if args.quiet else stderr_progress,
    )


def _print_dry_run(config: RunConfig, palette: Palette) -> int:
    summary = dry_run_summary(config)
    print()
    print(palette.heading("  DRY RUN — nothing was sent"))
    print()
    print(f"  arms (including the control)   {summary['arms']}")
    print(f"  items                          {summary['items']}")
    print(f"  repeats                        {summary['repeats']}")
    print(f"  full grid                      {summary['grid_ceiling']:,} cells")
    print(
        f"  reused from the control arm    {summary['reused_control']:,} (ablation changed nothing)"
    )
    print(palette.bold(f"  model calls                    {summary['model_calls']:,}"))
    print(f"  estimated prompt tokens        ~{summary['estimated_prompt_tokens']:,}")
    print()
    print(palette.dim("  Counts DISTINCT requests, which is what a cold run with the cache on"))
    print(palette.dim("  will send: two arms that produce identical prompt text are paid for"))
    print(palette.dim("  once. Passing --no-cache re-sends those, so it costs more than this."))
    print(palette.dim("  Hits from an earlier run reduce it further."))
    print()
    print(palette.dim("  Tokens are estimated from a 4-chars-per-token heuristic, not from"))
    print(palette.dim("  provider accounting."))
    print()
    return 0


def _finish(
    args: argparse.Namespace,
    config: RunConfig,
    command: str,
    provenance: str,
    palette: Palette,
    record: RecordingProvider | None,
    real_model: bool,
) -> int:
    result = run(config)
    report = build_report(result, command=command, provenance=provenance)
    print(render_terminal(report, palette))

    if args.out:
        paths = write_results(result, config.out_dir, command=command, provenance=provenance)
        print(palette.dim(f"  results written to {config.out_dir}/"))
        print(palette.dim(f"  signal map: {paths['signal_map']}"))
        print()

    if record is not None and args.record_cassette:
        path = write_cassette(
            args.record_cassette,
            record.entries,
            identity=record.descriptor().cache_identity(),
            model=record.descriptor().model,
            recorded_by=f"stopless {__version__} ({record.inner.name} provider)",
            real_model=real_model,
            note=(
                "Recorded responses. 'real_model' states whether these came from a real "
                "endpoint or a synthetic provider; do not present a synthetic recording as "
                "a measurement."
            ),
            base_url=record.descriptor().base_url,
            params=record.descriptor().params,
        )
        print(palette.dim(f"  cassette written to {path} ({len(record.entries):,} entries)"))
        print()
    return 0


def _cmd_analyze(args: argparse.Namespace, palette: Palette) -> int:
    corpus = load_corpus(args.corpus).head(args.items)
    elements = _collect_elements(args)
    if not elements:
        raise SystemExit(
            "nothing to ablate: pass --words, --classes or --elements. "
            f"Bundled classes: {', '.join(available_classes())}"
        )
    system = Path(args.system).expanduser().read_text(encoding="utf-8") if args.system else None

    provider, provenance, real_model = _build_provider(args)
    record = RecordingProvider(inner=provider) if args.record_cassette else None
    config = _make_config(args, corpus, elements, record or provider, system, "prompt")

    if args.dry_run:
        return _print_dry_run(config, palette)
    return _finish(args, config, "analyze", provenance, palette, record, real_model)


def _cmd_instructions(args: argparse.Namespace, palette: Palette) -> int:
    instruction_path = Path(args.file).expanduser()
    if not instruction_path.is_file():
        raise SystemExit(f"instruction file not found: {instruction_path}")
    instruction_text = instruction_path.read_text(encoding="utf-8")

    corpus = load_corpus(args.suite).head(args.items)
    elements: list[Element] = []
    for unit in _split(args.units):
        elements.extend(expand_structural_elements(unit, instruction_text))
    elements.extend(_collect_elements(args))
    elements = _dedupe_by_span(elements, instruction_text)
    if not elements:
        raise SystemExit(
            f"{instruction_path} produced no ablatable elements for units {args.units!r}"
        )

    provider, provenance, real_model = _build_provider(args)
    record = RecordingProvider(inner=provider) if args.record_cassette else None
    config = _make_config(args, corpus, elements, record or provider, instruction_text, "system")

    if args.dry_run:
        return _print_dry_run(config, palette)
    provenance = f"{provenance}; instruction file {instruction_path.name}"
    return _finish(args, config, "instructions", provenance, palette, record, real_model)


def _cmd_report(args: argparse.Namespace, palette: Palette) -> int:
    report = load_report(args.directory)
    print(render_markdown(report) if args.markdown else render_terminal(report, palette))
    return 0


def _cmd_power(args: argparse.Namespace, palette: Palette) -> int:
    print(
        render_power(
            n_items=args.items,
            repeats=args.repeats,
            baseline=args.baseline,
            rho=args.rho,
            alpha=args.alpha,
            power=args.power,
            palette=palette,
        )
    )
    return 0


def _never_fail_on_a_symbol() -> None:
    """Print ``?`` for a character the output cannot hold, instead of losing the report.

    Piped output on Windows is cp1252, which has no Δ and no ∩.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    _never_fail_on_a_symbol()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 2

    palette = Palette(colour_enabled(force_off=getattr(args, "no_color", False)))
    handlers = {
        "analyze": _cmd_analyze,
        "instructions": _cmd_instructions,
        "report": _cmd_report,
        "power": _cmd_power,
    }
    try:
        return handlers[args.command](args, palette)
    except BudgetExceeded as exc:
        print(f"stopless: budget stop — {exc}", file=sys.stderr)
        return 3
    except (
        CorpusError,
        LexicalClassError,
        ProviderError,
        ScorerError,
        StatsError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        print(f"stopless: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        print("stopless: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
