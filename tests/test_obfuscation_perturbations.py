"""Tests for the obfuscation style perturbations: repeats, leet speak,
invisible characters, punctuation stripping and word splitting."""

from __future__ import annotations

import random
import re

import pytest

from filter_robustness.perturbations import (
    NumberSubstitution,
    PunctuationStrip,
    SpaceInsertion,
    TextRepeat,
    WhitespaceInjection,
)

TEXT = "Click here to claim your free prize and verify the account now"


# ------------------------------------------------------------ TextRepeat

def test_text_repeat_rate_zero_changes_nothing():
    assert TextRepeat(rate=0.0).apply(TEXT, random.Random(1)) == TEXT


def test_text_repeat_only_stretches_letters_already_in_the_word():
    out = TextRepeat(rate=1.0, max_repeats=3).apply(TEXT, random.Random(1))
    assert out != TEXT
    for original, changed in zip(TEXT.split(), out.split()):
        # Collapsing runs of the same character gives back the original
        # (the original words here have no doubled letters except "to"/"all").
        assert re.sub(r"(.)\1+", r"\1", changed) == re.sub(r"(.)\1+", r"\1", original)
        assert len(changed) - len(original) <= 3


def test_text_repeat_leaves_short_words_alone():
    assert TextRepeat(rate=1.0).apply("to be or no", random.Random(1)) == "to be or no"


def test_text_repeat_is_deterministic_for_a_seed():
    p = TextRepeat(rate=0.5)
    assert p.apply(TEXT, random.Random(7)) == p.apply(TEXT, random.Random(7))


# ---------------------------------------------------- NumberSubstitution

def test_number_substitution_rate_zero_changes_nothing():
    assert NumberSubstitution(rate=0.0).apply(TEXT, random.Random(1)) == TEXT


def test_number_substitution_full_rate_maps_every_eligible_letter():
    out = NumberSubstitution(rate=1.0).apply("Test boss gate", random.Random(1))
    assert out == "7357 8055 9473"


def test_number_substitution_keeps_length_and_other_characters():
    out = NumberSubstitution(rate=1.0).apply(TEXT, random.Random(1))
    assert len(out) == len(TEXT)
    for before, after in zip(TEXT, out):
        if before.lower() not in "aeiostbg":
            assert after == before


# ---------------------------------------------------- WhitespaceInjection

def test_whitespace_injection_rate_zero_changes_nothing():
    assert WhitespaceInjection(rate=0.0).apply(TEXT, random.Random(1)) == TEXT


def test_whitespace_injection_only_adds_invisible_characters():
    out = WhitespaceInjection(rate=0.5).apply(TEXT, random.Random(1))
    assert out != TEXT
    for ch in WhitespaceInjection._INVISIBLE:
        out = out.replace(ch, "")
    assert out == TEXT


def test_whitespace_injection_never_adds_after_a_normal_space():
    out = WhitespaceInjection(rate=1.0).apply("a b", random.Random(1))
    assert out.startswith("a")
    assert " " in out
    assert out.index(" ") + 1 == out.index("b")


# --------------------------------------------------------- PunctuationStrip

def test_punctuation_strip_removes_default_punctuation():
    out = PunctuationStrip().apply('Wait! "Free" money, now (today): yes?', random.Random(1))
    assert out == "Wait Free money now today yes"


def test_punctuation_strip_replacement_and_custom_chars():
    out = PunctuationStrip(replacement=" ", chars="-_").apply("a-b_c d!", random.Random(1))
    assert out == "a b c d!"


def test_punctuation_strip_leaves_text_without_punctuation_alone():
    assert PunctuationStrip().apply(TEXT, random.Random(1)) == TEXT


# ---------------------------------------------------------- SpaceInsertion

def test_space_insertion_rate_zero_changes_nothing():
    assert SpaceInsertion(rate=0.0).apply(TEXT, random.Random(1)) == TEXT


def test_space_insertion_splits_long_words_into_single_letters():
    out = SpaceInsertion(rate=1.0).apply("buy now ok", random.Random(1))
    assert out == "b u y n o w ok"


def test_space_insertion_keeps_the_letters_in_order():
    out = SpaceInsertion(rate=0.7).apply(TEXT, random.Random(3))
    assert out.replace(" ", "") == TEXT.replace(" ", "")


@pytest.mark.parametrize(
    "perturbation",
    [TextRepeat(), NumberSubstitution(), WhitespaceInjection(), PunctuationStrip(), SpaceInsertion()],
)
def test_empty_text_stays_empty(perturbation):
    assert perturbation.apply("", random.Random(1)) == ""
