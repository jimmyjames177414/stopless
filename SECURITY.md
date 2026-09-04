# Security policy

## Reporting a vulnerability

Please use GitHub's **private vulnerability reporting** on this repository
(Security → Report a vulnerability). That opens a private thread rather than a public issue.

If private reporting is unavailable to you, open a public issue with the word `SECURITY` in
the title and **no exploit details**, just enough for a maintainer to get in touch.

Expect a first response within a week. This is a small project maintained in spare time;
there is no paid on-call and it would be dishonest to promise an SLA.

## Supported versions

v0.1 is pre-1.0. Only the latest release gets fixes.

## What Stopless does with your data

Worth stating plainly, since the tool exists to send your prompts to a model.

**Your prompts go to the endpoint you configure.** `--base-url` decides where. Point it at
`http://localhost:11434/v1` and nothing leaves your machine. Point it at a hosted provider
and your corpus goes to that provider under their terms, not ours.

**Responses are cached on disk in plaintext**, by default under `~/.cache/stopless/`. If your
prompts or responses are sensitive, use `--no-cache`, or set `--cache-dir` to somewhere you
control, and remember that a results directory contains the full text of every response in
`trials.jsonl`. Stopless does not encrypt it and does not pretend to.

**API keys are never logged, never cached, never written to a results file, never included in
a cache key, and never included in an error message.** Only the fact that a key was present
is recorded. `tests/test_providers.py::test_the_api_key_never_appears_in_the_descriptor` pins
that.

**Nothing is sent anywhere except the endpoint you configure.** There is no telemetry, no
analytics, no update check, and no network access at all outside `providers/openai_compatible.py`.

## The script scorer executes a command

`--scorer script --script-command '<program>'` runs a program you supply, with the model's
response on stdin and the expected value as `argv[1]`.

This is the only code-execution path in Stopless, and it is deliberately narrow:

- The command comes **only** from the command line. It is never read from a corpus file, a
  cassette, a results directory, or a lexical-class YAML. Sharing any Stopless data file can
  never cause code execution on someone else's machine.
- It is not a shell. The command is split with `shlex.split` and executed directly, so there
  is no shell interpolation of the model's response.
- It runs with a timeout (30s by default).

Model output still reaches your script on stdin, so treat it as untrusted input: a model can
be induced to emit whatever an attacker put in your corpus.

## Reviewing a corpus before you run it

A `prompts.jsonl` from an untrusted source is untrusted text you are about to send to a paid
endpoint. It cannot execute anything, but it can cost money. Use `--dry-run` to see the exact
call count first, and `--max-calls N` as a hard stop.

Lexical-class YAML files contain regexes, which are compiled and matched against your
prompts. A hostile regex can be made to backtrack pathologically. Stopless does not sandbox
or time-limit regex matching, so review class files from untrusted sources, for the same
caution you would apply to any regex you did not write.
