"""Stopless — measure which parts of a prompt your model actually needs.

Stopless deletes a declared element from every prompt in a corpus, re-runs the task,
and scores what changed against a mandatory control arm. The output is a *signal map*:
a per-model, per-task list of elements that are safe to remove, and elements whose
removal hurts — including **anti-stopwords**, words a classical stopword list would
throw away first but which this model measurably depends on.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
