"""Locate the bundled DATA files (lexical classes, reference stopword lists, schemas).

``data/`` and ``schemas/`` deliberately live at the repository root rather than inside
the package: they are contributable data, and a contributor adding a lexical class or a
language should never have to touch ``src/``. That means the lookup has to work in two
layouts:

1. **Installed wheel** — ``pyproject.toml`` force-includes them at ``stopless/_data`` and
   ``stopless/_schemas``.
2. **Repo checkout / editable install** — they sit at ``<repo>/data`` and ``<repo>/schemas``.

``STOPLESS_DATA_DIR`` / ``STOPLESS_SCHEMA_DIR`` override both, which is how a user points
Stopless at their own lexical classes without forking.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["data_dir", "lexical_class_dir", "reference_stopword_dir", "schema_dir"]

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parents[1]


def _resolve(env_var: str, packaged_name: str, repo_name: str) -> Path:
    override = os.environ.get(env_var)
    if override:
        path = Path(override).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"{env_var}={override!r} is not a directory")
        return path

    packaged = _PKG_DIR / packaged_name
    if packaged.is_dir():
        return packaged

    in_repo = _REPO_ROOT / repo_name
    if in_repo.is_dir():
        return in_repo

    raise FileNotFoundError(
        f"Could not locate the bundled {repo_name!r} directory. Looked in {packaged} and "
        f"{in_repo}. Set {env_var} to point at it explicitly."
    )


def data_dir() -> Path:
    """Root of the bundled data tree."""
    return _resolve("STOPLESS_DATA_DIR", "_data", "data")


def schema_dir() -> Path:
    """Root of the vendored CXS JSON Schema files."""
    return _resolve("STOPLESS_SCHEMA_DIR", "_schemas", "schemas")


def lexical_class_dir() -> Path:
    """Directory holding one YAML file per lexical class."""
    return data_dir() / "lexical_classes"


def reference_stopword_dir() -> Path:
    """Directory holding the bundled public stopword lists."""
    return data_dir() / "reference_stopwords"
