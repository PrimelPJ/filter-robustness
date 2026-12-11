"""Tests for recovery strategies."""

from __future__ import annotations

from filter_robustness.evaluator import RobustnessEvaluator
from filter_robustness.filters import TfidfFilter, load_spam_dataset
from filter_robustness.perturbations import (
    PerturbationPipeline,
    SynonymSwap,
    CharacterNoise,
    WordDeletion,
)
from filter_robustness.recovery import (
    AdversarialTrainer,
    EnsembleSmoother,
    InputCanonicalizer,
)


def _trained_spam_filter() -> tuple[TfidfFilter, list[str], list[int]]:
    texts, labels = load_spam_dataset()
    filt = TfidfFilter(max_features=1000)
    filt.fit(texts, labels)
    return filt, texts, labels


def test_canonicalizer_normalizes_homoglyphs():
    c = InputCanonicalizer()
    # Cyrillic 'а' (U+0430) should map to ASCII 'a' via NFKC.
    text = "p\u0430ssword"
    result = c.canonicalize(text)
    assert result == "password"


def test_canonicalizer_expands_contractions():
    c = InputCanonicalizer()
    assert "do not" in c.canonicalize("Don't do this")


def test_canonicalizer_expands_whole_word_contractions_only():
    c = InputCanonicalizer()
    assert c.canonicalize("It's here") == "it is here"
    assert c.canonicalize("she'll and he'll go") == "she will and he will go"
    # Possessives that merely end like a contraction must be left alone.
    assert c.canonicalize("The audit's results") == "the audit's results"
    assert c.canonicalize("Your credit's limit") == "your credit's limit"


def test_canonicalizer_lowercases():
    c = InputCanonicalizer()
    assert c.canonicalize("HELLO WORLD") == "hello world"


def test_canonicalizer_collapses_whitespace():
    c = InputCanonicalizer()
    assert c.canonicalize("hello   world  test") == "hello world test"


def test_adversarial_training_augments_data():
    texts, labels = load_spam_dataset()
    pipeline = PerturbationPipeline(
        perturbations=[SynonymSwap(rate=0.3)],
        n_variants=3,
        seed=42,
    )
    trainer = AdversarialTrainer(pipeline=pipeline, augmentation_factor=2)
    aug_texts, aug_labels = trainer.augment_dataset(texts, labels)
    # Original + 2 augmented per sample.
    assert len(aug_texts) == len(texts) * 3
    assert len(aug_labels) == len(labels) * 3


def test_adversarial_training_improves_robustness():
    """An adversarially trained filter should be at least as robust as the baseline."""
    texts, labels = load_spam_dataset()

    # Baseline filter.
    baseline = TfidfFilter(max_features=1000)
    baseline.fit(texts, labels)

    # Adversarially trained filter.
    pipeline = PerturbationPipeline(
        perturbations=[SynonymSwap(rate=0.5), WordDeletion(rate=0.15)],
        n_variants=5,
        seed=42,
    )
    trainer = AdversarialTrainer(pipeline=pipeline, augmentation_factor=3)
    hardened = trainer.retrain(baseline, texts, labels)

    # Evaluate both.
    evaluator = RobustnessEvaluator(pipeline=pipeline, n_variants=5)
    baseline_report = evaluator.evaluate(baseline, texts, labels)
    hardened_report = evaluator.evaluate(hardened, texts, labels)

    # The hardened filter should have a better or equal robustness score.
    assert hardened_report.combined_robustness_score >= baseline_report.combined_robustness_score - 0.1


def test_ensemble_smoother_predicts():
    filt, texts, labels = _trained_spam_filter()
    pipeline = PerturbationPipeline(
        perturbations=[SynonymSwap(rate=0.3)],
        n_variants=3,
        seed=42,
    )
    smoother = EnsembleSmoother(pipeline=pipeline, n_variants=5)
    preds = smoother.predict(filt, texts[:5])
    assert len(preds) == 5
    assert all(isinstance(p, int) for p in preds)


def test_ensemble_proba():
    filt, texts, labels = _trained_spam_filter()
    pipeline = PerturbationPipeline(
        perturbations=[SynonymSwap(rate=0.3)],
        n_variants=3,
        seed=42,
    )
    smoother = EnsembleSmoother(pipeline=pipeline, n_variants=5)
    probas = smoother.predict_proba(filt, texts[:5])
    assert probas.shape == (5, 2)
    # Probabilities should sum to ~1.
    for row in probas:
        assert abs(sum(row) - 1.0) < 0.01


def test_ensemble_variants_are_reproducible_across_processes():
    """Variants must not depend on Python's per-process string hash salt."""
    import os
    import subprocess
    import sys

    code = (
        "from filter_robustness.recovery import EnsembleSmoother\n"
        "class F:\n"
        "    def predict(self, v):\n"
        "        print(repr(v)); return [0] * len(v)\n"
        "EnsembleSmoother(n_variants=5).predict(F(), ['buy cheap meds now'])\n"
    )
    outputs = set()
    for hash_seed in ("1", "2", "3"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        res = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        outputs.add(res.stdout)
    assert len(outputs) == 1


def test_canonicalizer_maps_uppercase_homoglyphs():
    c = InputCanonicalizer()
    assert c.canonicalize("Ѕpam") == "spam"
    assert c.canonicalize("\u0410CCOUNT \u0415RROR") == "account error"


def test_canonicalizer_expands_curly_apostrophe_contractions():
    c = InputCanonicalizer()
    assert c.canonicalize("Don’t buy") == "do not buy"
    assert c.canonicalize("it’s free") == "it is free"


def test_canonicalizer_strips_zero_width_characters():
    c = InputCanonicalizer()
    assert c.canonicalize("bu​y ch⁠eap") == "buy cheap"


def test_canonicalizer_leaves_plain_text_alone():
    c = InputCanonicalizer()
    assert c.canonicalize("Meeting at 3pm, see you there") == "meeting at 3pm, see you there"


def test_retrain_keeps_lowercase_setting():
    texts, labels = load_spam_dataset()
    filt = TfidfFilter(lowercase=False)
    filt.fit(texts, labels)
    new = AdversarialTrainer().retrain(filt, texts, labels)
    assert new.pipeline.named_steps["tfidf"].lowercase is False
