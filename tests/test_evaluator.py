"""Tests for the robustness evaluation harness."""

from __future__ import annotations

import pytest

from filter_robustness.evaluator import RobustnessEvaluator
from filter_robustness.filters import TfidfFilter, load_spam_dataset
from filter_robustness.perturbations import (
    PerturbationPipeline,
    SynonymSwap,
    CharacterNoise,
    WordDeletion,
)


def _trained_spam_filter() -> tuple[TfidfFilter, list[str], list[int]]:
    texts, labels = load_spam_dataset()
    filt = TfidfFilter(max_features=1000)
    filt.fit(texts, labels)
    return filt, texts, labels


def test_evaluator_produces_report():
    filt, texts, labels = _trained_spam_filter()
    pipeline = PerturbationPipeline(
        perturbations=[SynonymSwap(rate=0.3)],
        n_variants=3,
        seed=42,
    )
    evaluator = RobustnessEvaluator(pipeline=pipeline, n_variants=3)
    report = evaluator.evaluate(filt, texts, labels)

    assert 0.0 <= report.clean_accuracy <= 1.0
    assert 0.0 <= report.combined_perturbed_accuracy <= 1.0
    assert 0.0 <= report.combined_robustness_score <= 1.0
    assert len(report.per_strategy) == 1
    assert report.n_samples == len(texts)


def test_clean_accuracy_high():
    """A TF-IDF model trained and tested on the same data should be near-perfect."""
    filt, texts, labels = _trained_spam_filter()
    pipeline = PerturbationPipeline(
        perturbations=[SynonymSwap(rate=0.3)],
        n_variants=3,
        seed=42,
    )
    evaluator = RobustnessEvaluator(pipeline=pipeline, n_variants=3)
    report = evaluator.evaluate(filt, texts, labels)
    assert report.clean_accuracy > 0.85


def test_perturbation_degrades_accuracy():
    """Perturbed accuracy should be lower than or equal to clean accuracy."""
    filt, texts, labels = _trained_spam_filter()
    pipeline = PerturbationPipeline(
        perturbations=[
            SynonymSwap(rate=0.5),
            CharacterNoise(rate=0.1, mode="mixed"),
            WordDeletion(rate=0.2),
        ],
        n_variants=5,
        seed=42,
    )
    evaluator = RobustnessEvaluator(pipeline=pipeline, n_variants=5)
    report = evaluator.evaluate(filt, texts, labels)
    # Combined perturbed accuracy should not exceed clean (on average).
    # We allow a small margin for statistical noise on tiny datasets.
    assert report.combined_perturbed_accuracy <= report.clean_accuracy + 0.05


def test_report_summary_format():
    filt, texts, labels = _trained_spam_filter()
    pipeline = PerturbationPipeline(
        perturbations=[SynonymSwap(rate=0.3)],
        n_variants=3,
        seed=42,
    )
    evaluator = RobustnessEvaluator(pipeline=pipeline, n_variants=3)
    report = evaluator.evaluate(filt, texts, labels)
    summary = report.summary()
    assert "ROBUSTNESS EVALUATION REPORT" in summary
    assert "Clean accuracy" in summary
    assert "Worst strategy" in summary


def test_multiple_strategies_independent():
    """Each strategy should be evaluated independently."""
    filt, texts, labels = _trained_spam_filter()
    pipeline = PerturbationPipeline(
        perturbations=[SynonymSwap(rate=0.3), CharacterNoise(rate=0.05)],
        n_variants=3,
        seed=42,
    )
    evaluator = RobustnessEvaluator(pipeline=pipeline, n_variants=3)
    report = evaluator.evaluate(filt, texts, labels)
    assert len(report.per_strategy) == 2
    names = {s.name for s in report.per_strategy}
    assert len(names) == 2


def test_per_class_uses_matching_clean_predictions_with_multiple_strategies():
    """A filter that is always right must show 100% clean accuracy in every class."""
    import numpy as np
    from filter_robustness.perturbations import Perturbation

    class Identity(Perturbation):
        def __init__(self, label: str) -> None:
            self._label = label

        @property
        def name(self) -> str:
            return self._label

        def apply(self, text, rng):
            return text

    class LabelFromText:
        """Stub filter: the last character of the text is its class."""

        def predict(self, texts):
            return [int(t[-1]) for t in texts]

        def predict_proba(self, texts):
            probas = np.zeros((len(texts), 2))
            for i, t in enumerate(texts):
                probas[i, int(t[-1])] = 1.0
            return probas

    texts = ["a0", "b0", "c1", "d1"]
    labels = [0, 0, 1, 1]
    pipeline = PerturbationPipeline(perturbations=[Identity("x"), Identity("y")])
    report = RobustnessEvaluator(pipeline=pipeline, n_variants=1).evaluate(
        LabelFromText(), texts, labels
    )
    for info in report.per_class.values():
        assert info["clean_acc"] == 1.0
        assert info["perturbed_acc"] == 1.0
        assert info["flip_rate"] == 0.0


def test_per_class_keeps_highest_label_when_a_class_is_absent():
    """Labels 0 and 2 only: class 2 must be reported, not cut off."""
    import numpy as np
    from filter_robustness.perturbations import Perturbation

    class Identity(Perturbation):
        @property
        def name(self) -> str:
            return "identity"

        def apply(self, text, rng):
            return text

    class LabelFromText:
        def predict(self, texts):
            return [int(t[-1]) for t in texts]

        def predict_proba(self, texts):
            probas = np.zeros((len(texts), 3))
            for i, t in enumerate(texts):
                probas[i, int(t[-1])] = 1.0
            return probas

    texts = ["a0", "b0", "c2", "d2"]
    labels = [0, 0, 2, 2]
    pipeline = PerturbationPipeline(perturbations=[Identity()])
    report = RobustnessEvaluator(pipeline=pipeline, n_variants=1).evaluate(
        LabelFromText(), texts, labels
    )
    assert report.per_class[2]["clean_acc"] == 1.0
    assert report.per_class[2]["perturbed_acc"] == 1.0


def test_confidence_shift_uses_true_class_column_for_offset_labels():
    """Labels 1 and 2 (no class 0): probability columns are 0 and 1, not 1 and 2."""
    import numpy as np

    texts, labels = load_spam_dataset()
    offset = [label + 1 for label in labels]  # ham=1, spam=2
    filt = TfidfFilter(max_features=1000)
    filt.fit(texts, offset)

    perturbation = CharacterNoise(rate=0.3)
    pipeline = PerturbationPipeline(perturbations=[perturbation], n_variants=2, seed=7)
    evaluator = RobustnessEvaluator(pipeline=pipeline, n_variants=2)
    report = evaluator.evaluate(filt, texts, offset)

    _, strat_probas, strat_labels = evaluator._evaluate_strategy(filt, texts, offset, perturbation)
    clean_probas = filt.predict_proba(texts)
    expected = []
    for k, label in enumerate(strat_labels):
        column = int(np.searchsorted(filt.pipeline.classes_, label))
        expected.append(strat_probas[k][column] - clean_probas[k // 2][column])

    assert report.per_strategy[0].confidence_shift == pytest.approx(float(np.mean(expected)))


def test_predict_detail_returns_class_label_not_column_index():
    texts, labels = load_spam_dataset()
    offset = [label + 1 for label in labels]
    filt = TfidfFilter(max_features=1000)
    filt.fit(texts, offset)

    detail = filt.predict_detail(texts[0])  # an obvious spam message
    assert detail.label == 2
    assert detail.confidence == pytest.approx(float(detail.probabilities.max()))
