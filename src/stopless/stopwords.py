"""Reference stopword lists — the other half of the ``anti-stopword`` band.

An anti-stopword is an element whose removal measurably hurts **and** which a classical
stopword list would have thrown away first. That intersection is the project's thesis
expressed as code, and it is only as meaningful as the list you intersect against — so the
list is always named in the output, never implied. See ``data/reference_stopwords/README.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from stopless.resources import reference_stopword_dir

__all__ = ["DEFAULT_LIST", "StopwordList", "available_stopword_lists", "load_stopword_list"]

DEFAULT_LIST = "en_nltk"


@dataclass(frozen=True)
class StopwordList:
    """A named list of stopwords, carrying its own provenance to the report."""

    name: str
    words: frozenset[str]
    source: Path

    def __contains__(self, term: str) -> bool:
        return term.strip().lower() in self.words

    def __len__(self) -> int:
        return len(self.words)

    def covers(self, term: str) -> bool:
        """Is ``term`` on this list?

        A multi-word phrase counts only if the phrase itself is listed. Stopword lists are
        lists of *words*, and quietly deciding that ``as far as I know`` is a stopword
        because ``as`` is on the list would manufacture anti-stopwords out of nothing.
        """
        return term.strip().lower() in self.words


def available_stopword_lists(directory: Path | None = None) -> list[str]:
    root = directory or reference_stopword_dir()
    return sorted(p.stem for p in root.glob("*.txt"))


def load_stopword_list(
    name_or_path: str = DEFAULT_LIST, directory: Path | None = None
) -> StopwordList:
    """Load a bundled list by name, or any file by path.

    Format: one lowercase word per line, ``#`` starts a comment, blank lines ignored.
    """
    candidate = Path(name_or_path).expanduser()
    if candidate.suffix and candidate.is_file():
        path = candidate
        name = candidate.stem
    else:
        root = directory or reference_stopword_dir()
        path = root / f"{name_or_path}.txt"
        name = name_or_path
        if not path.is_file():
            options = ", ".join(available_stopword_lists(root)) or "(none found)"
            raise FileNotFoundError(
                f"unknown stopword list {name_or_path!r}. Bundled lists: {options}. "
                f"Pass a path to use your own."
            )

    words = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip().lower()
        if line:
            words.add(line)
    if not words:
        raise ValueError(f"stopword list {path} is empty")
    return StopwordList(name=name, words=frozenset(words), source=path)
