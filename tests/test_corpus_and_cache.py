"""Corpus loading and the response cache."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stopless.cache import ResponseCache, default_cache_dir
from stopless.corpus import CorpusError, load_corpus
from stopless.providers.base import Completion
from stopless.stopwords import (
    DEFAULT_LIST,
    available_stopword_lists,
    load_stopword_list,
)


def write(path: Path, *records: dict[str, object]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


class TestCorpus:
    def test_loads_a_valid_file_and_hashes_it(self, tmp_path: Path) -> None:
        path = write(tmp_path / "c.jsonl", {"id": "a", "prompt": "p", "expected": "e"})
        corpus = load_corpus(path)
        assert len(corpus) == 1
        assert corpus.ids == ("a",)
        assert len(corpus.sha256) == 64
        assert corpus.to_dataset_record()["n_items"] == 1

    def test_blank_lines_and_comments_are_skipped(self, tmp_path: Path) -> None:
        path = tmp_path / "c.jsonl"
        path.write_text(
            '\n// a comment\n{"id": "a", "prompt": "p", "expected": "e"}\n\n', encoding="utf-8"
        )
        assert len(load_corpus(path)) == 1

    def test_meta_is_carried_through(self, tmp_path: Path) -> None:
        path = write(
            tmp_path / "c.jsonl",
            {"id": "a", "prompt": "p", "expected": "e", "meta": {"negated": True}},
        )
        assert load_corpus(path).items[0].meta == {"negated": True}

    def test_duplicate_ids_are_rejected_because_they_break_the_pairing(
        self, tmp_path: Path
    ) -> None:
        path = write(
            tmp_path / "c.jsonl",
            {"id": "a", "prompt": "p", "expected": "e"},
            {"id": "a", "prompt": "q", "expected": "f"},
        )
        with pytest.raises(CorpusError, match="duplicate id"):
            load_corpus(path)

    @pytest.mark.parametrize(
        ("record", "message"),
        [
            ({"prompt": "p", "expected": "e"}, "missing required key 'id'"),
            ({"id": "a", "expected": "e"}, "missing required key 'prompt'"),
            ({"id": "a", "prompt": "p"}, "missing required key 'expected'"),
            ({"id": "", "prompt": "p", "expected": "e"}, "'id' must not be empty"),
            ({"id": "a", "prompt": "  ", "expected": "e"}, "'prompt' must not be empty"),
            ({"id": "a", "prompt": "p", "expected": "e", "meta": 3}, "'meta' must be an object"),
        ],
    )
    def test_malformed_records_name_the_line(
        self, tmp_path: Path, record: dict[str, object], message: str
    ) -> None:
        path = write(tmp_path / "c.jsonl", record)
        with pytest.raises(CorpusError, match=message) as error:
            load_corpus(path)
        assert ":1:" in str(error.value)

    def test_invalid_json_names_the_line(self, tmp_path: Path) -> None:
        path = tmp_path / "c.jsonl"
        path.write_text('{"id": "a"\n', encoding="utf-8")
        with pytest.raises(CorpusError, match=":1: invalid JSON"):
            load_corpus(path)

    def test_a_non_object_line_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "c.jsonl"
        path.write_text("[1, 2, 3]\n", encoding="utf-8")
        with pytest.raises(CorpusError, match="must be a JSON object"):
            load_corpus(path)

    def test_an_empty_file_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "c.jsonl"
        path.write_text("\n\n", encoding="utf-8")
        with pytest.raises(CorpusError, match="no items found"):
            load_corpus(path)

    def test_a_missing_file_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(CorpusError, match="not found"):
            load_corpus(tmp_path / "absent.jsonl")

    def test_head_keeps_provenance(self, tmp_path: Path) -> None:
        path = write(
            tmp_path / "c.jsonl",
            *({"id": f"i{n}", "prompt": "p", "expected": "e"} for n in range(5)),
        )
        corpus = load_corpus(path)
        limited = corpus.head(2)
        assert len(limited) == 2
        assert limited.sha256 == corpus.sha256, "the dataset hash still describes the whole file"
        assert corpus.head(None) is corpus
        assert corpus.head(99) is corpus

    def test_head_rejects_a_non_positive_limit(self, tmp_path: Path) -> None:
        path = write(tmp_path / "c.jsonl", {"id": "a", "prompt": "p", "expected": "e"})
        with pytest.raises(CorpusError, match="--items"):
            load_corpus(path).head(0)

    def test_the_shipped_demo_corpora_load(
        self, negation_qa_dir: Path, instruction_dir: Path
    ) -> None:
        assert len(load_corpus(negation_qa_dir / "prompts.jsonl")) == 120
        assert len(load_corpus(instruction_dir / "tasks.jsonl")) == 40


class TestCache:
    def test_round_trip(self, tmp_path: Path) -> None:
        cache = ResponseCache(directory=tmp_path, enabled=True)
        key = cache.key("id", None, "prompt", 0)
        assert cache.get(key) is None
        cache.put(key, Completion(text="yes", prompt_tokens=5, completion_tokens=1))
        hit = cache.get(key)
        assert hit is not None
        assert hit.text == "yes"
        assert hit.prompt_tokens == 5
        assert cache.stats() == {"hits": 1, "misses": 1}

    def test_repeat_index_is_part_of_the_key(self, tmp_path: Path) -> None:
        cache = ResponseCache(directory=tmp_path)
        assert cache.key("id", None, "p", 0) != cache.key("id", None, "p", 1)

    def test_disabled_cache_stores_nothing(self, tmp_path: Path) -> None:
        cache = ResponseCache(directory=tmp_path, enabled=False)
        key = cache.key("id", None, "p", 0)
        cache.put(key, Completion(text="yes"))
        assert cache.get(key) is None
        assert cache.stats() == {"hits": 0, "misses": 0}
        assert not any(tmp_path.iterdir())

    def test_a_corrupt_entry_is_a_miss_not_a_crash(self, tmp_path: Path) -> None:
        cache = ResponseCache(directory=tmp_path, enabled=True)
        key = cache.key("id", None, "p", 0)
        cache.put(key, Completion(text="yes"))
        path = tmp_path / key[:2] / f"{key}.json"
        path.write_text("{ truncated", encoding="utf-8")
        assert cache.get(key) is None

    def test_entries_are_sharded_by_key_prefix(self, tmp_path: Path) -> None:
        cache = ResponseCache(directory=tmp_path, enabled=True)
        key = cache.key("id", None, "p", 0)
        cache.put(key, Completion(text="yes"))
        assert (tmp_path / key[:2] / f"{key}.json").is_file()

    def test_no_temporary_files_are_left_behind(self, tmp_path: Path) -> None:
        cache = ResponseCache(directory=tmp_path, enabled=True)
        cache.put(cache.key("id", None, "p", 0), Completion(text="yes"))
        assert not list(tmp_path.rglob("*.tmp"))

    def test_default_directory_respects_xdg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("XDG_CACHE_HOME", "/tmp/xdg-example")
        assert default_cache_dir() == Path("/tmp/xdg-example/stopless")
        monkeypatch.delenv("XDG_CACHE_HOME")
        assert default_cache_dir().name == "stopless"


class TestStopwordList:
    def test_the_bundled_list_loads_and_is_the_documented_size(self) -> None:
        """198 entries. data/reference_stopwords/README.md explains the provenance."""
        listing = load_stopword_list(DEFAULT_LIST)
        assert len(listing) == 198
        assert listing.covers("i'm")
        assert listing.name == "en_nltk"

    def test_thesis_words_that_are_on_the_list(self) -> None:
        listing = load_stopword_list()
        for word in ("not", "only", "before", "no", "nor", "after", "until", "while"):
            assert listing.covers(word), f"{word} should be on the NLTK list"

    def test_thesis_words_that_are_not_on_the_list(self) -> None:
        """These can only reach must-keep, never anti-stopword. The README tabulates it."""
        listing = load_stopword_list()
        for word in ("without", "unless", "except", "never", "neither", "cannot"):
            assert not listing.covers(word), f"{word} is not on the NLTK list"

    def test_a_multi_word_phrase_is_not_a_stopword_because_its_parts_are(self) -> None:
        """Otherwise anti-stopwords could be manufactured out of nothing."""
        assert not load_stopword_list().covers("as far as I know")

    def test_lookup_is_case_insensitive(self) -> None:
        assert load_stopword_list().covers("  NOT ")

    def test_a_custom_list_can_be_loaded_from_a_path(self, tmp_path: Path) -> None:
        path = tmp_path / "mine.txt"
        path.write_text("# a comment\nwithout\n\nexcept\n", encoding="utf-8")
        listing = load_stopword_list(str(path))
        assert listing.covers("without")
        assert listing.covers("except")
        assert not listing.covers("not")
        assert len(listing) == 2

    def test_an_unknown_name_lists_the_bundled_ones(self) -> None:
        with pytest.raises(FileNotFoundError, match="Bundled lists"):
            load_stopword_list("klingon")

    def test_an_empty_list_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.txt"
        path.write_text("# nothing\n", encoding="utf-8")
        with pytest.raises(ValueError, match="is empty"):
            load_stopword_list(str(path))

    def test_available_lists_includes_the_default(self) -> None:
        assert DEFAULT_LIST in available_stopword_lists()
