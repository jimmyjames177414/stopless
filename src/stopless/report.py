"""Write CXS results, render the markdown report, and print the terminal map.

The renderers consume ``report.json`` rather than the in-memory ``RunResult``, which is
what makes ``stopless report results/`` able to re-render — and re-read — a finished run
without re-calling a model. Trials and outcomes are separate files for the same reason: a
run can be re-scored later without paying for it twice.

``signal-map.json`` is the durable artifact and the point of the whole exercise. It is a
committable, diffable statement of "for this model, on this task, these elements are safe
to delete and these will bite you", and it carries its own caveats so it cannot be quoted
without them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from stopless import __version__
from stopless.classify import BAND_HEADINGS, BAND_ORDER
from stopless.runner import RunResult
from stopless.stats import a_priori_mde
from stopless.terminal import Palette, hr
from stopless.types import CXS_VERSION, RunManifest, utc_now

__all__ = [
    "build_report",
    "build_signal_map",
    "load_report",
    "render_markdown",
    "render_terminal",
    "write_results",
]

_CAVEATS = [
    "Deletion shortens the prompt, and length alone changes model behaviour. `--ablation-mode mask` partly controls for this; nothing fully does.",
    "Effects are measured one element at a time. Removing two elements together is not the sum of their separate effects.",
    "Results are specific to this model, this task and this corpus. They do not transfer, and nothing here should be read as if they do.",
    "`anti-stopword` is an intersection with a named reference stopword list. A different list gives a different set.",
    "Scoring is exact-match style. Open-ended generation needs a judge, which v0.1 deliberately does not ship.",
]


def _element_record(result: Any) -> dict[str, Any]:
    effect = result.effect
    classification = result.classification
    record: dict[str, Any] = {
        "element": result.element_id,
        "label": result.label,
        "selector": {"type": result.selector_type, "value": result.selector_value},
        "description": result.description,
        "occurrence_items": result.occurrence_items,
        "occurrence_spans": result.occurrence_spans,
        "on_reference_stopword_list": result.on_reference_list,
        "token_delta": round(result.token_delta, 2),
        "token_delta_source": result.token_delta_source,
    }
    if result.skipped_reason:
        record["skipped_reason"] = result.skipped_reason
        return record
    if effect is None or classification is None:  # pragma: no cover - defensive
        record["skipped_reason"] = "no effect estimate"
        return record

    record.update(
        {
            "band": classification.band,
            "band_reason": classification.reason,
            "degenerate_interval": classification.degenerate_interval,
            "effect_pp": round(effect.point_pp, 3),
            "ci_pp": [round(effect.ci_low_pp, 3), round(effect.ci_high_pp, 3)],
            "ci_width_pp": round(effect.ci_width_pp, 3),
            "n_items": effect.n_items,
            "repeats": effect.repeats,
            "p_value": None if effect.p_value is None else round(effect.p_value, 6),
            "p_holm": None if effect.p_holm is None else round(effect.p_holm, 6),
            "observed_mde_pp": None if effect.mde_pp is None else round(effect.mde_pp, 3),
            "control_score": None
            if result.control_score is None
            else round(result.control_score, 4),
            "ablated_score": None
            if result.ablated_score is None
            else round(result.ablated_score, 4),
        }
    )
    return record


def build_report(
    result: RunResult, command: str = "analyze", provenance: str = ""
) -> dict[str, Any]:
    """Everything a renderer needs, and nothing it would have to recompute."""
    config = result.config
    descriptor = config.provider.descriptor()
    measured = [r for r in result.elements if r.measured]
    mdes = sorted(
        r.effect.mde_pp for r in measured if r.effect is not None and r.effect.mde_pp is not None
    )
    median_mde = mdes[len(mdes) // 2] if mdes else None

    stopword_list = config.stopword_list
    return {
        "cxs_version": CXS_VERSION,
        "tool": {"name": "stopless", "version": __version__},
        "command": command,
        "experiment_id": config.experiment_id,
        "created_at": utc_now(),
        "model": descriptor.to_json(),
        "provenance": provenance,
        "dataset": config.corpus.to_dataset_record(),
        "scorer": config.scorer.name,
        "n_items": result.n_items,
        "repeats": config.repeats,
        "ablation": {
            "mode": config.ablation_mode,
            "target": config.ablation_target,
            "mask_token": config.mask_token if config.ablation_mode == "mask" else None,
            "scope": config.scope,
        },
        "control_score": round(result.control_score, 4),
        "determinism": result.determinism,
        "model_calls": result.model_calls,
        "reused_control": result.reused_control,
        "cache": result.cache_stats,
        "tokens": {
            "source": result.tokens_source,
            "prompt": result.prompt_tokens,
            "completion": result.completion_tokens,
        },
        "statistics": {
            "alpha": config.alpha,
            "power": config.power,
            "resamples": config.resamples,
            "seed": config.seed,
            "ci_method": "percentile bootstrap over items",
            "p_value_method": "two-sided sign-flip permutation test",
            "multiplicity": f"Holm across {len(measured)} element(s)",
            "median_observed_mde_pp": None if median_mde is None else round(median_mde, 3),
        },
        "thresholds": {
            "safe_pp": config.thresholds.safe_pp,
            "material_pp": config.thresholds.material_pp,
            "wide_pp": config.thresholds.wide_pp,
        },
        "reference_stopword_list": (
            {
                "name": stopword_list.name,
                "size": len(stopword_list),
                # The file name only: signal-map.json is meant to be committed.
                "source": stopword_list.source.name,
            }
            if stopword_list
            else None
        ),
        "elements": [_element_record(r) for r in result.elements],
        "warnings": result.warnings,
        "caveats": _CAVEATS,
        "duration_s": round(result.duration_s, 2),
    }


def build_signal_map(report: dict[str, Any]) -> dict[str, Any]:
    """The committable artifact: what is safe to delete, and what is not."""
    measured = [e for e in report["elements"] if "band" in e]
    by_band: dict[str, list[str]] = {}
    for element in measured:
        by_band.setdefault(element["band"], []).append(element["element"])

    return {
        "signal_map_version": 1,
        "cxs_version": report["cxs_version"],
        "tool": report["tool"],
        "experiment_id": report["experiment_id"],
        "generated_at": report["created_at"],
        "model": report["model"],
        "task": {
            "dataset": report["dataset"]["name"],
            "dataset_sha256": report["dataset"]["sha256"],
            "scorer": report["scorer"],
            "n_items": report["n_items"],
            "repeats": report["repeats"],
            "control_score": report["control_score"],
        },
        "ablation": report["ablation"],
        "reference_stopword_list": report["reference_stopword_list"],
        "bands": {band: sorted(by_band.get(band, [])) for band in BAND_ORDER},
        "elements": [
            {
                "element": e["element"],
                "band": e["band"],
                "effect_pp": e["effect_pp"],
                "ci_pp": e["ci_pp"],
                "p_holm": e["p_holm"],
                "observed_mde_pp": e["observed_mde_pp"],
                "n_items": e["n_items"],
                "occurrence_items": e["occurrence_items"],
                "token_delta": e["token_delta"],
                "on_reference_stopword_list": e["on_reference_stopword_list"],
            }
            for e in measured
        ],
        "not_present_in_corpus": sorted(
            e["element"] for e in report["elements"] if e.get("skipped_reason")
        ),
        "caveats": report["caveats"],
        "warnings": report["warnings"],
    }


def _repeats(number: int) -> str:
    return f"{number} repeat" + ("" if number == 1 else "s")


def _fmt_delta(value: float, source: str) -> str:
    marker = "~" if source == "estimated" else ""
    return f"{marker}{value:+.0f}"


def _display_name(element: dict[str, Any], label_width: int = 40) -> str:
    """``not`` for a word; ``line[7] 'Write the answer in lowercase.'`` for a structural one.

    A structural element's index is meaningless on its own — the whole value of
    ``stopless instructions`` is being told *which line* earned its tokens. The label is
    truncated inside the quotes rather than by slicing the finished string, so the quoting
    is never left unbalanced.
    """
    name = str(element["element"])
    if name.startswith("lexical:"):
        return name[len("lexical:") :]
    label = str(element.get("label") or "")
    if element["selector"]["type"] == "structural" and label:
        if len(label) > label_width:
            label = label[: label_width - 1].rstrip() + "…"
        return f"{element['selector']['value']} {label!r}"
    return name


def render_terminal(report: dict[str, Any], palette: Palette | None = None) -> str:
    """The screenshot-able artifact. Plain ASCII when colour is off."""
    paint = palette or Palette(False)
    lines: list[str] = []
    measured = [e for e in report["elements"] if "band" in e]
    skipped = [e for e in report["elements"] if e.get("skipped_reason")]

    width = max([22, *(len(_display_name(e)) for e in measured)]) if measured else 22
    lines.append("")
    lines.append(
        paint.bold(f"  {'element':<{width}}{'effect':>9}  {'95% CI':<20}{'tok Δ':>7}{'n':>6}")
    )
    lines.append(f"  {hr(width + 42)}")

    for band in BAND_ORDER:
        in_band = [e for e in measured if e["band"] == band]
        if not in_band:
            continue
        in_band.sort(key=lambda e: e["effect_pp"])
        heading = BAND_HEADINGS[band]
        colour = {
            "anti-stopword": paint.red,
            "must-keep": paint.yellow,
            "removal-helps": paint.magenta,
            "task-dependent": paint.grey,
            "low-information": paint.cyan,
            "safe-to-remove": paint.green,
        }[band]
        lines.append("")
        lines.append(colour(heading))
        for element in in_band:
            name = _display_name(element)
            ci = f"[{element['ci_pp'][0]:+.1f}, {element['ci_pp'][1]:+.1f}]"
            if element.get("degenerate_interval"):
                ci += " †"
            delta = _fmt_delta(element["token_delta"], element["token_delta_source"])
            lines.append(
                f"  {name:<{width}}{element['effect_pp']:>+8.1f}pp  {ci:<20}"
                f"{delta:>7}{element['n_items']:>6}"
            )

    if any(e.get("degenerate_interval") for e in measured):
        lines.append("")
        lines.append(
            paint.grey(
                "  † every paired observation was identical, so the bootstrap interval was "
                "zero-width. The band was decided from the rule-of-three bound (±300/n pp) "
                "instead, because no variation is not the same as no uncertainty."
            )
        )

    alpha = report["statistics"]["alpha"]
    unproven = [
        f"{_display_name(e)} {e['p_holm']:.2f}"
        for e in measured
        if e["band"] in ("anti-stopword", "must-keep", "removal-helps")
        and e["p_holm"] is not None
        and e["p_holm"] >= alpha
    ]
    if unproven:
        lines.append("")
        lines.append(
            paint.yellow(
                f"  not significant (p Holm, {alpha:g} or more): {', '.join(unproven)}. The band "
                "comes from the interval alone; this p-value does not rule out chance."
            )
        )

    if skipped:
        names = ", ".join(sorted(_display_name(e) for e in skipped))
        lines.append("")
        lines.append(paint.grey(f"  not present in this corpus: {names}"))

    stats = report["statistics"]
    mde = stats["median_observed_mde_pp"]
    tokens = report["tokens"]
    lines.append("")
    lines.append(
        paint.dim(
            f"  model {report['model']['model']} · {report['n_items']} items · "
            f"{_repeats(report['repeats'])} · {report['model_calls']:,} model calls · "
            f"median observed MDE " + ("n/a" if mde is None else f"{mde:.1f}pp")
        )
    )
    lines.append(
        paint.dim(
            f"  control accuracy {report['control_score'] * 100:.1f}% · scorer {report['scorer']} · "
            f"ablation {report['ablation']['mode']} · scope {report['ablation']['scope']} · "
            f"{report['determinism']}"
        )
    )
    reference = report["reference_stopword_list"]
    lines.append(
        paint.dim(
            f"  95% percentile bootstrap over items ({stats['resamples']:,} resamples) · "
            f"p-values sign-flip permutation, {stats['multiplicity']}"
        )
    )
    if reference:
        lines.append(
            paint.dim(
                f"  anti-stopword band = must-keep ∩ {reference['name']} "
                f"({reference['size']} words) · prompt tokens {tokens['prompt']:,} "
                f"({tokens['source'] if report['model_calls'] else 'nothing was sent'})"
            )
        )
    if report["provenance"]:
        lines.append(paint.dim(f"  {report['provenance']}"))
    for warning in report["warnings"]:
        lines.append(paint.yellow(f"  ! {warning}"))
    lines.append("")
    return "\n".join(lines)


def render_markdown(report: dict[str, Any]) -> str:
    """A report.md a human can read and a reviewer can check."""
    measured = [e for e in report["elements"] if "band" in e]
    skipped = [e for e in report["elements"] if e.get("skipped_reason")]
    stats = report["statistics"]
    reference = report["reference_stopword_list"]

    out: list[str] = []
    out.append(f"# Stopless run `{report['experiment_id']}`")
    out.append("")
    out.append(f"- **Command**: `stopless {report['command']}`")
    out.append(f"- **Model**: `{report['model']['model']}` via `{report['model']['provider']}`")
    out.append(
        f"- **Corpus**: `{report['dataset']['name']}` "
        f"({report['dataset']['n_items']} items, sha256 `{report['dataset']['sha256'][:16]}…`)"
    )
    out.append(f"- **Scorer**: `{report['scorer']}`")
    out.append(
        f"- **Design**: {report['n_items']} items × {_repeats(report['repeats'])}, "
        f"paired against a mandatory `noop` control; ablation mode "
        f"`{report['ablation']['mode']}`, scope `{report['ablation']['scope']}`"
    )
    out.append(f"- **Control accuracy**: {report['control_score'] * 100:.1f}%")
    out.append(
        f"- **Model calls**: {report['model_calls']:,} "
        f"({report['reused_control']:,} arms reused the control response because the ablation "
        f"changed nothing; cache {report['cache']['hits']} hits / {report['cache']['misses']} misses)"
    )
    out.append(f"- **Determinism**: `{report['determinism']}`")
    if report["provenance"]:
        out.append(f"- **Provenance**: {report['provenance']}")
    out.append("")

    if report["warnings"]:
        out.append("## Warnings")
        out.append("")
        for warning in report["warnings"]:
            out.append(f"- {warning}")
        out.append("")

    out.append("## Results")
    out.append("")
    out.append(
        "| element | band | effect | 95% CI | p (raw) | p (Holm) | observed MDE | tok Δ | n | occurs in |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for element in sorted(measured, key=lambda e: (BAND_ORDER.index(e["band"]), e["effect_pp"])):
        ci = f"[{element['ci_pp'][0]:+.1f}, {element['ci_pp'][1]:+.1f}]"
        mde = "n/a" if element["observed_mde_pp"] is None else f"{element['observed_mde_pp']:.1f}pp"
        p_raw = "n/a" if element["p_value"] is None else f"{element['p_value']:.4f}"
        p_holm = "n/a" if element["p_holm"] is None else f"{element['p_holm']:.4f}"
        delta = _fmt_delta(element["token_delta"], element["token_delta_source"])
        marker = " †" if element.get("degenerate_interval") else ""
        raw_label = str(element.get("label") or "").replace("|", "\\|")
        label = f" — {raw_label}" if raw_label else ""
        out.append(
            f"| `{element['element']}`{label} | `{element['band']}` | "
            f"{element['effect_pp']:+.1f}pp | {ci}{marker} | {p_raw} | {p_holm} | {mde} | "
            f"{delta} | {element['n_items']} | {element['occurrence_items']} items |"
        )
    out.append("")
    if any(e.get("degenerate_interval") for e in measured):
        out.append(
            "† Every paired observation was identical, so the bootstrap interval came back "
            "zero-width. The band was decided from the rule-of-three bound (±300/n pp) instead: "
            "no observed variation is not the same as no uncertainty."
        )
        out.append("")

    if skipped:
        out.append("### Not measured")
        out.append("")
        for element in skipped:
            out.append(f"- `{element['element']}` — {element['skipped_reason']}")
        out.append("")

    out.append("## How to read this")
    out.append("")
    out.append(
        f"Effect is `ablated − control` in percentage points, so a negative number means removing "
        f"the element cost accuracy. Every band is assigned from the **interval**, never the point "
        f"estimate: an element whose interval spans zero is `task-dependent` however large its "
        f"midpoint looks. Intervals are {int((1 - stats['alpha']) * 100)}% percentile bootstrap over "
        f"**items** ({stats['resamples']:,} resamples, seed {stats['seed']}); p-values come from a "
        f"two-sided sign-flip permutation test and are {stats['multiplicity']}."
    )
    out.append("")
    median_mde = stats["median_observed_mde_pp"]
    if median_mde is not None:
        out.append(
            f"The median observed minimum detectable effect at this N is **{median_mde:.1f}pp** "
            f"(α={stats['alpha']}, power={stats['power']}). An element reported as having no effect "
            f"could still have one smaller than that — 'no effect' and 'underpowered' are different "
            f"claims and this number is what separates them. `stopless power` sizes a run before you "
            f"spend anything."
        )
        out.append("")

    if reference:
        out.append(
            f"`anti-stopword` = `must-keep` **and** present in `{reference['name']}` "
            f"({reference['size']} words, `{reference['source']}`). A different reference list "
            f"produces a different set from the identical measurement."
        )
        out.append("")

    out.append("## Caveats")
    out.append("")
    for caveat in report["caveats"]:
        out.append(f"- {caveat}")
    out.append("")
    return "\n".join(out)


def _without_home(text: str) -> str:
    """``text`` with the user's home folder written as ``~``.

    The last line of defence for what a user types into the run itself, such as a
    ``--script-command`` with an absolute path: results are meant to be shared.
    """
    home = str(Path.home())
    if home == Path.home().anchor:
        return text
    for spelling in {home, json.dumps(home)[1:-1], Path.home().as_posix()}:
        text = re.sub(re.escape(spelling) + r"(?![\w.-])", "~", text)
    return text


def write_results(
    result: RunResult,
    out_dir: str | Path,
    command: str = "analyze",
    provenance: str = "",
) -> dict[str, Path]:
    """Write the full CXS results directory. Returns the paths written."""
    directory = Path(out_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    config = result.config

    report = build_report(result, command=command, provenance=provenance)
    signal_map = build_signal_map(report)

    manifest = RunManifest(
        experiment_id=config.experiment_id,
        tool_version=__version__,
        models=[config.provider.descriptor()],
        interventions=result.interventions,
        dataset=config.corpus.to_dataset_record(),
        scorer=config.scorer.name,
        repeats=config.repeats,
        seed=config.seed,
        determinism="deterministic" if result.determinism == "deterministic" else "stochastic",
        cache=result.cache_stats,
        totals={
            "model_calls": result.model_calls,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "tokens_source": result.tokens_source,
        },
        environment=_environment(),
        notes=provenance,
    )

    paths = {
        "manifest": directory / "manifest.json",
        "interventions": directory / "interventions.json",
        "trials": directory / "trials.jsonl",
        "outcomes": directory / "outcomes.jsonl",
        "report_json": directory / "report.json",
        "report_md": directory / "report.md",
        "signal_map": directory / "signal-map.json",
    }

    def lines(records: list[Any]) -> str:
        return "".join(json.dumps(record.to_json()) + "\n" for record in records)

    contents = {
        "manifest": json.dumps(manifest.to_json(), indent=2) + "\n",
        "interventions": json.dumps([i.to_json() for i in result.interventions], indent=2) + "\n",
        "trials": lines(result.trials),
        "outcomes": lines(result.outcomes),
        "report_json": json.dumps(report, indent=2) + "\n",
        "report_md": render_markdown(report),
        "signal_map": json.dumps(signal_map, indent=2) + "\n",
    }
    for name, text in contents.items():
        paths[name].write_text(_without_home(text), encoding="utf-8")
    return paths


def load_report(directory: str | Path) -> dict[str, Any]:
    """Read back a finished run's ``report.json`` so it can be re-rendered."""
    path = Path(directory).expanduser()
    if path.is_dir():
        path = path / "report.json"
    if not path.is_file():
        raise FileNotFoundError(f"no report.json at {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or "elements" not in document:
        raise ValueError(f"{path}: not a Stopless report")
    return document


def render_power(
    n_items: int,
    repeats: int,
    baseline: float,
    rho: float,
    alpha: float,
    power: float,
    palette: Palette | None = None,
) -> str:
    """``stopless power`` output: what this design can and cannot detect, before you pay."""
    paint = palette or Palette(False)
    mde = a_priori_mde(n_items, repeats, baseline, rho, alpha, power) * 100.0

    lines = [
        "",
        paint.heading("  POWER: what a run this size could detect"),
        "",
        f"  items                 {n_items}",
        f"  repeats per arm       {repeats}",
        f"  assumed accuracy      {baseline:.1%}",
        f"  assumed pairing rho   {rho:g}",
        f"  alpha / power         {alpha:g} / {power:g}",
        "",
        paint.bold(f"  minimum detectable effect   {mde:.2f}pp"),
        "",
        paint.dim("  An effect smaller than that will not be distinguishable from zero at this N."),
        paint.dim("  Scaling: the MDE falls with the square root of items, so detecting half the"),
        paint.dim("  effect costs four times the run."),
        "",
        paint.dim(
            f"  items needed for a given effect (repeats={repeats}, accuracy={baseline:.1%}):"
        ),
    ]
    for target_pp in (1.0, 2.0, 5.0, 10.0):
        needed = _items_for(target_pp / 100.0, repeats, baseline, rho, alpha, power)
        lines.append(paint.dim(f"    detect {target_pp:>4.1f}pp   →  {needed:,} items"))
    lines.append("")
    lines.append(
        paint.dim(
            "  Model: per-item Bernoulli scores, arms correlated within an item by rho, two-sided"
        )
    )
    lines.append(
        paint.dim(
            "  test. Raising rho shrinks the MDE, so it is the assumption to be sceptical of."
        )
    )
    lines.append("")
    return "\n".join(lines)


def _items_for(
    target: float, repeats: int, baseline: float, rho: float, alpha: float, power: float
) -> int:
    """Invert the MDE formula: the smallest N whose MDE is at or below ``target``."""
    import math

    from stopless.stats import z_score

    variance = 2.0 * baseline * (1.0 - baseline) * (1.0 - rho) / repeats
    factor = z_score(1 - alpha / 2) + z_score(power)
    return max(2, math.ceil(variance * (factor / target) ** 2))


def _environment() -> dict[str, str]:
    import platform
    import sys

    return {
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "platform": platform.system().lower(),
    }
