# Vendored CXS v0.1 schemas

These are a **vendored copy** of the Context Experiment Interchange Spec (CXS) v0.1, drafted
2026-09-02. CXS is a *file format*, not a library. Stopless does not import another project
to use it and no other project imports Stopless.

That is deliberate. Five repositories that `pip install` each other rise and fall together
and cannot be cloned in isolation. A duplicated 200-line schema file is cheaper than a
five-way version knot, and interop becomes a claim about files that a conformance test can
actually check.

## Conformance

A project is CXS v0.1 conformant if:

1. it writes `manifest.json` with `cxs_version: "0.1"` and every required field;
2. its `trials.jsonl` and `outcomes.jsonl` validate against these schemas;
3. it ships a test asserting 1 and 2 **on a real run of its own demo**.

Stopless's is `tests/test_cxs_conformance.py`, and it runs the offline cassette demo rather
than validating a hand-written fixture. No project may claim conformance without that test,
because a schema nobody validates against is a wish.

## Files

| File | Emitted by Stopless |
|---|---|
| `run_manifest.schema.json` | yes — `manifest.json` |
| `intervention.schema.json` | yes — `interventions.json`, and inline in the manifest |
| `trial.schema.json` | yes — `trials.jsonl` |
| `outcome.schema.json` | yes — `outcomes.jsonl` |
| `model_descriptor.schema.json` | yes — inline |
| `context_unit.schema.json` | no — vendored for readers |
| `failure_predicate.schema.json` | no — vendored for readers |

`ContextUnit` and `FailurePredicate` are part of the shared vocabulary but Stopless v0.1
has no use for them: it ablates spans of text rather than addressing a unit tree, and it
scores against a task metric rather than testing a failure predicate. They are shipped so
that a reader handed a Stopless results directory alongside another tool's output is
reading one spec and not two.

## Spec 0.1.1: the `verdict` field

`Outcome.verdict` was added to CXS on 2026-09-02 as an optional, additive field, because
`passed` is a boolean and a boolean cannot represent a third outcome. Folding `inconclusive`
into `passed: false` reports an unresolved trial as a failure, which is precisely the kind of
number this portfolio exists to argue against.

Stopless's position:

- **It accepts it.** The vendored `outcome.schema.json` permits `verdict`, so a Stopless
  reader can validate another producer's 0.1.1 output. A vendored schema that rejects
  conformant files is worse than no schema.
- **It emits it**, as `"true"` / `"false"` derived from `passed`, which the spec requires to
  agree. All six Stopless scorers are binary, so it can never produce `inconclusive` or
  `error`; emitting `verdict` anyway costs one derived property and stops a
  `verdict`-only reader skipping every record Stopless writes.
- **`cxs_version` stays `"0.1"`.** The field is additive and Stopless uses none of the
  behaviour that 0.1.1 exists to enable, so claiming the newer version would overstate what
  the files demonstrate.

An aggregator reading Stopless output must still count `inconclusive` and `error` separately
if it also reads producers that emit them, and must never fold either into a pass rate.

## Stopless extension fields

Two fields are Stopless additions rather than CXS v0.1, and any CXS reader may ignore both:

- `totals.tokens_source` in the manifest — `provider_usage` or `estimated`. Without it a
  token count from a 4-chars-per-token heuristic is indistinguishable from real provider
  accounting, and Stopless would be presenting a guess as a measurement.
- `report.json` and `signal-map.json` in the results directory are Stopless-specific and
  have no CXS schema. They are derived artifacts; `trials.jsonl` is the source of truth and
  can be re-scored into a different report at any time.

`report.md` is likewise not part of the spec — CXS defines it as the human-readable
rendering and says nothing about its contents.
