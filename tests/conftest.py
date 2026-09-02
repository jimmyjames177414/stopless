"""Shared fixtures. Nothing here touches the network or needs an API key."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def schema_dir() -> Path:
    return REPO_ROOT / "schemas"


@pytest.fixture(scope="session")
def negation_qa_dir() -> Path:
    return REPO_ROOT / "examples" / "negation_qa"


@pytest.fixture(scope="session")
def instruction_dir() -> Path:
    return REPO_ROOT / "examples" / "instruction_ablation"


@pytest.fixture
def tiny_corpus(tmp_path: Path) -> Path:
    """A four-item corpus: two negated, two not. Small enough to reason about by hand."""
    items = [
        {
            "id": "t.0",
            "prompt": "Context: A widget is a tool.\nQuestion: Is a widget a tool?",
            "expected": "yes",
        },
        {
            "id": "t.1",
            "prompt": "Context: A widget is a tool.\nQuestion: Is a widget not a tool?",
            "expected": "no",
        },
        {
            "id": "t.2",
            "prompt": "Context: A gadget is a plant.\nQuestion: Is a gadget a plant?",
            "expected": "yes",
        },
        {
            "id": "t.3",
            "prompt": "Context: A gadget is a plant.\nQuestion: Is a gadget not a plant?",
            "expected": "no",
        },
    ]
    path = tmp_path / "tiny.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    return path
