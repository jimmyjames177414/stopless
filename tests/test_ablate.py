"""Ablation tests: does deletion leave text a model can be fairly asked about?

The property that matters most is the last one in :class:`TestRepairIsSafe` — repair must be
a **no-op on undamaged text**. Only the ablated arm is repaired, so any edit repair makes to
clean input is a difference between the arms that is not the ablation, and every effect
measured on that item is contaminated.
"""

from __future__ import annotations

import pytest

from stopless.ablate import (
    DEFAULT_MASK_TOKEN,
    ablate,
    estimate_tokens,
    repair,
    repair_would_alter,
    sha256_text,
)
from stopless.selectors import LexicalElement, StructuralElement, load_class
from stopless.selectors.lexclass import LexicalClassElement


def delete(text: str, term: str) -> str:
    return ablate(text, LexicalElement(term).spans(text)).text


class TestRepairIsSafe:
    @pytest.mark.parametrize(
        "clean",
        [
            "Is a widget a tool?",
            "Answer with a single lowercase word.\nContext: A widget is a tool.\nQuestion: Is it?",
            "# Title\n\n- One rule.\n- Another rule.\n\nEnd.\n",
            "Call foo() with args[0] and {'k': 'v'}; then stop.",
            'Return "" when empty, and use a::b in C++.',
            "def f(x):\n    return x  # keep me\n",
            "Numbers: 1, 2, 3. Done.",
        ],
    )
    def test_repair_is_a_noop_on_clean_text(self, clean: str) -> None:
        assert repair(clean) == clean
        assert not repair_would_alter(clean)

    def test_repair_is_idempotent(self) -> None:
        damaged = "Question: ,  is a widget  a tool ?"
        once = repair(damaged)
        assert repair(once) == once

    def test_double_spaces_are_left_alone(self) -> None:
        """Not damage. Separator whitespace is absorbed at the cut, not collapsed globally."""
        assert repair("spaced  out  prompt") == "spaced  out  prompt"

    def test_repair_would_alter_flags_text_the_pass_reformats(self) -> None:
        assert repair_would_alter("trailing space   \nnext line")
        assert repair_would_alter("a space before the full stop .")
        assert repair_would_alter("three\n\n\n\nblank lines")


class TestDeletionDamage:
    def test_double_space_is_collapsed(self) -> None:
        assert delete("Do not stop", "not") == "Do stop"

    def test_stranded_comma_after_a_colon_is_repaired(self) -> None:
        """The colon starts a sentence, so the next word is also promoted to a capital."""
        assert delete("Question: Please, is it a tool?", "please") == "Question: Is it a tool?"

    def test_leading_comma_at_a_line_start_is_removed(self) -> None:
        assert delete("Actually, it works\n", "actually") == "It works\n"

    def test_indentation_is_preserved(self) -> None:
        """A global whitespace collapse would re-indent every code block in the prompt."""
        source = "def f(x):\n    return not x\n"
        assert delete(source, "not") == "def f(x):\n    return x\n"

    def test_deleting_the_first_word_of_an_indented_line_keeps_the_indent(self) -> None:
        source = "Rules:\n    please stop here\n"
        assert delete(source, "please") == "Rules:\n    stop here\n"

    def test_orphaned_punctuation_pair_collapses(self) -> None:
        assert delete("Stop, actually, now.", "actually") == "Stop, now."

    def test_space_before_terminal_punctuation_is_removed(self) -> None:
        assert delete("Is it a tool really ?", "really") == "Is it a tool?"

    def test_an_emptied_bullet_is_dropped_entirely(self) -> None:
        source = "- please\n- keep this\n"
        assert delete(source, "please") == "- keep this\n"

    def test_sentence_initial_capital_is_promoted_to_the_next_word(self) -> None:
        assert delete("Actually the file is here.", "actually") == "The file is here."

    def test_deletion_before_punctuation_absorbs_the_space_to_its_left(self) -> None:
        assert delete("Stop actually.", "actually") == "Stop."

    def test_capital_promotion_survives_intervening_punctuation(self) -> None:
        assert delete("Please, the file is here.", "please") == "The file is here."

    def test_capital_promotion_only_fires_at_a_sentence_start(self) -> None:
        """Mid-sentence removal must not start SHOUTING at the reader."""
        assert delete("Keep the actually useful part.", "actually") == "Keep the useful part."

    def test_lowercase_words_are_not_promoted(self) -> None:
        assert delete("stop actually now", "actually") == "stop now"

    def test_deletion_can_produce_a_grammatical_opposite(self) -> None:
        """Repair fixes typography, never sense. This is the point of the whole tool."""
        assert delete("Do not delete the file.", "not") == "Do delete the file."


class TestMaskMode:
    def test_mask_substitutes_one_token_per_removed_word(self) -> None:
        result = ablate("Do not stop", LexicalElement("not").spans("Do not stop"), mode="mask")
        assert result.text == f"Do {DEFAULT_MASK_TOKEN} stop"

    def test_mask_preserves_word_count_for_a_phrase(self) -> None:
        source = "It is, as far as I know, correct."
        result = ablate(source, LexicalElement("as far as I know").spans(source), mode="mask")
        assert result.text.count(DEFAULT_MASK_TOKEN) == 5

    def test_mask_holds_word_count_where_delete_does_not(self) -> None:
        source = "It is, as far as I know, correct."
        spans = LexicalElement("as far as I know").spans(source)
        deleted = ablate(source, spans, mode="delete")
        masked = ablate(source, spans, mode="mask")

        assert len(deleted.text.split()) < len(source.split())
        assert len(masked.text.split()) == len(source.split())
        assert deleted.token_delta < masked.token_delta

    def test_mask_is_a_partial_control_not_a_solution(self) -> None:
        """Word count is held exactly. Token count is not, and the README says so.

        One mask token stands in for one word however long that word was, so masking a long
        word still shortens the prompt in tokens. That residue is why the report prints the
        token delta beside every effect instead of claiming the confound is handled.
        """
        source = "Avoid internationalisation here."
        spans = LexicalElement("internationalisation").spans(source)
        masked = ablate(source, spans, mode="mask")

        assert len(masked.text.split()) == len(source.split())
        assert masked.token_delta < 0

    def test_custom_mask_token(self) -> None:
        source = "Do not stop"
        result = ablate(source, LexicalElement("not").spans(source), mode="mask", mask_token="[X]")
        assert result.text == "Do [X] stop"


class TestAblationResult:
    def test_control_arm_is_byte_identical(self) -> None:
        """The control must never be quietly reformatted, or the comparison stops being paired."""
        source = "spaced  out  prompt with  damage"
        result = ablate(source, [])
        assert result.text == source
        assert result.raw == source
        assert result.raw_sha256 == result.repaired_sha256 == sha256_text(source)
        assert not result.changed
        assert result.spans_removed == 0
        assert result.token_delta == 0

    def test_records_both_raw_and_repaired_hashes(self) -> None:
        source = "Do not  stop, actually."
        result = ablate(source, LexicalElement("actually").spans(source))
        assert result.raw != result.text, "repair must have done something here"
        assert result.raw_sha256 != result.repaired_sha256
        assert result.raw_sha256 == sha256_text(result.raw)
        assert result.repaired_sha256 == sha256_text(result.text)

    def test_token_delta_is_negative_for_a_deletion(self) -> None:
        source = "The quick brown fox jumps over the lazy dog."
        result = ablate(source, LexicalElement("the").spans(source))
        assert result.token_delta < 0
        assert result.spans_removed == 2

    def test_absent_element_leaves_the_prompt_untouched(self) -> None:
        source = "Nothing to see."
        result = ablate(source, LexicalElement("zebra").spans(source))
        assert not result.changed
        assert result.occurrences == 0

    def test_json_form_carries_the_audit_trail(self) -> None:
        source = "Do not stop."
        payload = ablate(source, LexicalElement("not").spans(source)).to_json()
        assert payload["mode"] == "delete"
        assert payload["spans_removed"] == 1
        assert payload["token_delta_estimated"] < 0
        assert len(str(payload["raw_sha256"])) == 64


class TestStructuralAblation:
    def test_deleting_a_line_removes_it_cleanly(self) -> None:
        source = "# Title\n\n- one\n- two\n"
        element = StructuralElement("bullet", 0)
        assert ablate(source, element.spans(source)).text == "# Title\n\n- two\n"

    def test_deleting_a_section_removes_its_body(self) -> None:
        source = "# A\n\ntext a\n\n## B\n\ntext b\n\n## C\n\ntext c\n"
        result = ablate(source, StructuralElement("section", 1).spans(source))
        assert "text b" not in result.text
        assert "text a" in result.text
        assert "text c" in result.text

    def test_deleting_everything_leaves_an_empty_document(self) -> None:
        source = "# Only heading\n\nBody.\n"
        result = ablate(source, StructuralElement("section", 0).spans(source))
        assert result.text.strip() == ""
        assert result.changed


class TestOverlappingSpans:
    def test_class_with_overlapping_members_does_not_corrupt_the_text(self) -> None:
        element = LexicalClassElement(load_class("negation"))
        source = "There is no one here and I don't care."
        result = ablate(source, element.spans(source))
        assert "no one" not in result.text
        assert "care" in result.text


class TestTokenEstimate:
    def test_longer_text_estimates_more_tokens(self) -> None:
        assert estimate_tokens("a b c") < estimate_tokens("a b c d e f g")

    def test_punctuation_counts(self) -> None:
        assert estimate_tokens("hi!") > estimate_tokens("hi")

    def test_empty_text_is_zero(self) -> None:
        assert estimate_tokens("") == 0

    def test_long_words_cost_more_than_one_token(self) -> None:
        assert estimate_tokens("internationalisation") > 1
