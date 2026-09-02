"""Selector tests: contractions, sentence-initial capitalisation, punctuation adjacency."""

from __future__ import annotations

import pytest

from stopless.selectors import (
    STRUCTURAL_UNITS,
    LexicalClassElement,
    LexicalClassError,
    LexicalElement,
    NoopElement,
    Span,
    StructuralElement,
    available_classes,
    class_member_elements,
    expand_structural_elements,
    find_structural_spans,
    load_all_classes,
    load_class,
    merge_spans,
    parse_element_spec,
)


def texts(element: object, source: str) -> list[str]:
    return [span.text for span in element.spans(source)]  # type: ignore[attr-defined]


class TestLexical:
    def test_finds_every_occurrence(self) -> None:
        source = "Do not stop, and do not start."
        assert texts(LexicalElement("not"), source) == ["not", "not"]

    def test_is_case_insensitive_at_a_sentence_start(self) -> None:
        """Sentence-initial capitalisation must not hide an occurrence."""
        source = "Not everything matters. But not everything is free."
        spans = LexicalElement("not").spans(source)
        assert [s.text for s in spans] == ["Not", "not"]
        assert spans[0].start == 0

    def test_respects_word_boundaries(self) -> None:
        source = "nothing is knotted or notable"
        assert texts(LexicalElement("not"), source) == []

    def test_does_not_match_inside_a_contraction(self) -> None:
        """`lexical:not` is the word 'not'. Contracted negation is a pattern in the class."""
        assert texts(LexicalElement("not"), "do not; don't; cannot") == ["not"]

    def test_a_contraction_suffix_term_drops_the_left_boundary(self) -> None:
        """'n't' is a suffix: its left neighbour is a word character by definition."""
        assert texts(LexicalElement("n't"), "I don't and you won't") == ["n't", "n't"]

    def test_punctuation_adjacency(self) -> None:
        source = "Not, or not; or (not) or 'not' or not."
        assert texts(LexicalElement("not"), source) == ["Not", "not", "not", "not", "not"]

    def test_phrase_spans_a_line_break(self) -> None:
        """Whitespace inside a term matches any run of whitespace, newlines included."""
        source = "As far as\n  I know, it holds."
        assert texts(LexicalElement("as far as I know"), source) == ["As far as\n  I know"]

    def test_id_and_selector_are_normalised(self) -> None:
        element = LexicalElement("  NOT  ")
        assert element.id == "lexical:not"
        assert element.selector_type == "lexical"
        assert element.selector_value == "not"
        assert element.implementation == "stopless.selectors.lexical:v1"

    def test_empty_term_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            LexicalElement("   ")

    def test_special_regex_characters_are_literal(self) -> None:
        assert texts(LexicalElement("c++"), "we use c++ here") == ["c++"]


class TestLexicalClasses:
    def test_every_bundled_class_loads(self) -> None:
        classes = load_all_classes()
        assert set(classes) >= {
            "negation",
            "exception",
            "hedging",
            "politeness",
            "filler",
            "temporal",
            "modal",
            "article",
        }
        for name, lexical_class in classes.items():
            assert lexical_class.name == name
            assert lexical_class.description
            assert lexical_class.specs

    def test_negation_class_catches_contracted_forms(self) -> None:
        negation = load_class("negation")
        source = "I don't know and I won’t guess."
        found = [span.text for span in negation.find(source)]
        assert "n't" in found
        assert "n’t" in found, "the typographic apostrophe must be covered too"

    def test_class_element_removes_every_member_at_once(self) -> None:
        element = LexicalClassElement(load_class("article"))
        assert element.id == "class:article"
        assert element.selector_type == "lexical_class"
        assert sorted(texts(element, "The cat, a dog and an owl.")) == ["The", "a", "an"]

    def test_class_members_explode_into_individual_elements(self) -> None:
        """--classes negation must surface `not` on its own, or no anti-stopword is findable."""
        members = class_member_elements(load_class("negation"))
        ids = {element.id for element in members}
        assert "lexical:not" in ids
        assert "lexical:without" in ids
        assert "pattern:n't" in ids

    def test_thesis_words_are_present_in_the_shipped_data(self) -> None:
        """not / without / unless / except / only / before, per the project's own hypothesis."""
        vocabulary = {
            term.lower()
            for lexical_class in load_all_classes().values()
            for term in lexical_class.word_terms
        }
        assert {"not", "without", "unless", "except", "only", "before"} <= vocabulary

    def test_unknown_class_names_the_available_ones(self) -> None:
        with pytest.raises(LexicalClassError, match="Available"):
            load_class("klingon")

    def test_malformed_class_files_are_rejected_with_the_path(self, tmp_path) -> None:
        (tmp_path / "broken.yaml").write_text("name: broken\n", encoding="utf-8")
        with pytest.raises(LexicalClassError, match="description"):
            load_class("broken", tmp_path)

        (tmp_path / "empty.yaml").write_text(
            "name: empty\ndescription: nothing here\n", encoding="utf-8"
        )
        with pytest.raises(LexicalClassError, match="at least one word or pattern"):
            load_class("empty", tmp_path)

        (tmp_path / "dupe.yaml").write_text(
            "name: dupe\ndescription: d\nwords: ['no', 'No']\n", encoding="utf-8"
        )
        with pytest.raises(LexicalClassError, match="duplicate"):
            load_class("dupe", tmp_path)

    def test_unquoted_no_is_caught_with_a_yaml_specific_message(self, tmp_path) -> None:
        """YAML 1.1 turns bare `no` into False, and `no` is a negation word we care about."""
        (tmp_path / "trap.yaml").write_text(
            "name: trap\ndescription: d\nwords: [not, no]\n", encoding="utf-8"
        )
        with pytest.raises(LexicalClassError, match="Quote it"):
            load_class("trap", tmp_path)

    def test_the_shipped_negation_class_does_not_fall_into_that_trap(self) -> None:
        assert "no" in {term.lower() for term in load_class("negation").word_terms}

    def test_filename_and_name_must_agree(self, tmp_path) -> None:
        (tmp_path / "alpha.yaml").write_text(
            "name: beta\ndescription: d\nwords: [x]\n", encoding="utf-8"
        )
        with pytest.raises(LexicalClassError, match="but the file is"):
            load_class("alpha", tmp_path)

    def test_available_classes_is_sorted(self) -> None:
        assert available_classes() == sorted(available_classes())


DOCUMENT = """# Title

Intro line about the thing.

## Rules

- You must never log a token.
- Be brief.

For example, prefer short answers.

```python
print("hi")
```

## Tone

Be kind. Be direct.
"""


class TestStructural:
    def test_every_declared_unit_is_implemented(self) -> None:
        for unit in STRUCTURAL_UNITS:
            find_structural_spans(unit, DOCUMENT)

    def test_unknown_unit_names_the_available_ones(self) -> None:
        with pytest.raises(ValueError, match="Available"):
            find_structural_spans("stanza", DOCUMENT)

    def test_lines_skip_blank_lines(self) -> None:
        lines = find_structural_spans("line", DOCUMENT)
        assert all(span.text.strip() for span in lines)
        assert lines[0].text == "# Title\n"

    def test_line_spans_include_the_trailing_newline(self) -> None:
        """Otherwise deleting a line leaves an empty one behind."""
        assert all(
            span.text.endswith("\n") for span in find_structural_spans("line", DOCUMENT)[:-1]
        )

    def test_bullets(self) -> None:
        bullets = find_structural_spans("bullet", DOCUMENT)
        assert [span.text.strip() for span in bullets] == [
            "- You must never log a token.",
            "- Be brief.",
        ]

    def test_headings(self) -> None:
        headings = [span.text.strip() for span in find_structural_spans("heading", DOCUMENT)]
        assert headings == ["# Title", "## Rules", "## Tone"]

    def test_sections_run_to_the_next_heading_of_the_same_or_higher_level(self) -> None:
        sections = find_structural_spans("section", DOCUMENT)
        assert len(sections) == 3
        assert sections[0].text == DOCUMENT, "a lone H1 section spans the whole document"
        assert sections[1].text.startswith("## Rules")
        assert sections[1].text.rstrip().endswith("```")
        assert sections[2].text.startswith("## Tone")

    def test_examples_catch_fenced_blocks_and_lead_ins(self) -> None:
        examples = [span.text for span in find_structural_spans("example", DOCUMENT)]
        assert any(text.startswith("For example") for text in examples)
        assert any("print(" in text for text in examples)

    def test_constraints_catch_normative_modals(self) -> None:
        constraints = [span.text.strip() for span in find_structural_spans("constraint", DOCUMENT)]
        assert "- You must never log a token." in constraints
        assert "- Be brief." not in constraints

    def test_sentences_split_on_terminal_punctuation(self) -> None:
        spans = find_structural_spans("sentence", "One thing. Two things! Three?")
        assert [span.display() for span in spans] == ["One thing.", "Two things!", "Three?"]

    def test_sentences_do_not_split_on_common_abbreviations(self) -> None:
        spans = find_structural_spans("sentence", "Use a tool, e.g. a hammer. Then stop.")
        assert [span.display() for span in spans] == ["Use a tool, e.g. a hammer.", "Then stop."]

    def test_paragraphs(self) -> None:
        spans = find_structural_spans("paragraph", "One.\n\nTwo.\n\n\nThree.")
        assert [span.display() for span in spans] == ["One.", "Two.", "Three."]

    def test_index_out_of_range_finds_nothing_rather_than_failing(self) -> None:
        """A structural element that does not exist in this document is absent, not an error."""
        assert StructuralElement("heading", 99).spans(DOCUMENT) == []

    def test_element_identity(self) -> None:
        element = StructuralElement("line", 3)
        assert element.id == "structural:line[3]"
        assert element.selector_value == "line[3]"
        assert element.selector_type == "structural"

    def test_rejects_a_bad_unit_or_index(self) -> None:
        with pytest.raises(ValueError):
            StructuralElement("stanza", 0)
        with pytest.raises(ValueError):
            StructuralElement("line", -1)

    def test_expansion_labels_each_element_with_its_content(self) -> None:
        elements = expand_structural_elements("bullet", DOCUMENT)
        assert [element.label for element in elements] == [
            "- You must never log a token.",
            "- Be brief.",
        ]


class TestSpansAndParsing:
    def test_merge_overlapping_spans_reslices_from_the_source(self) -> None:
        source = "no one is here"
        merged = merge_spans([Span(0, 2, "no"), Span(0, 6, "no one"), Span(10, 14, "here")], source)
        assert [(span.start, span.end, span.text) for span in merged] == [
            (0, 6, "no one"),
            (10, 14, "here"),
        ]

    def test_span_rejects_an_inverted_range(self) -> None:
        with pytest.raises(ValueError):
            Span(5, 2, "x")

    def test_noop_finds_nothing(self) -> None:
        element = NoopElement()
        assert element.id == "noop"
        assert element.spans("anything at all") == []

    @pytest.mark.parametrize(
        "spec",
        ["noop", "lexical:not", "class:negation", "pattern:n't", "structural:line[3]"],
    )
    def test_element_specs_round_trip(self, spec: str) -> None:
        assert parse_element_spec(spec).id == spec

    def test_unparseable_spec_explains_the_grammar(self) -> None:
        with pytest.raises(ValueError, match="Expected one of"):
            parse_element_spec("wat:huh")

    def test_unknown_pattern_label_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="no bundled lexical class"):
            parse_element_spec("pattern:zzz")
