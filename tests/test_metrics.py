"""Tests for the robustness metrics."""

import numpy as np
import pytest

from filter_robustness.metrics import (
    accuracy_drop,
    confidence_shift,
    flip_rate,
    mean_robustness_score,
    per_class_robustness,
    relative_accuracy_drop,
    robustness_score,
    worst_case_accuracy,
)


class TestAccuracyDrops:
    def test_absolute_drop(self):
        assert accuracy_drop(0.9, 0.6) == pytest.approx(0.3)

    def test_drop_never_negative_when_perturbed_is_better(self):
        assert accuracy_drop(0.6, 0.9) == 0.0

    def test_relative_drop_is_share_of_clean_accuracy_lost(self):
        assert relative_accuracy_drop(0.8, 0.4) == pytest.approx(0.5)

    def test_relative_drop_with_zero_clean_accuracy(self):
        assert relative_accuracy_drop(0.0, 0.5) == 0.0

    def test_relative_drop_never_negative(self):
        assert relative_accuracy_drop(0.5, 0.9) == 0.0


class TestRobustnessScore:
    def test_ratio_of_perturbed_to_clean(self):
        assert robustness_score(0.8, 0.4) == pytest.approx(0.5)

    def test_capped_at_one(self):
        assert robustness_score(0.5, 0.9) == 1.0

    def test_zero_clean_accuracy_gives_zero(self):
        assert robustness_score(0.0, 0.5) == 0.0

    def test_mean_over_strategies(self):
        scores = {"a": 0.4, "b": 0.8}
        assert mean_robustness_score(scores, 0.8) == pytest.approx(0.75)

    def test_mean_with_no_strategies_or_no_clean_accuracy(self):
        assert mean_robustness_score({}, 0.8) == 0.0
        assert mean_robustness_score({"a": 0.5}, 0.0) == 0.0


class TestWorstCase:
    def test_picks_lowest_accuracy(self):
        assert worst_case_accuracy({"a": 0.7, "b": 0.2, "c": 0.5}) == ("b", 0.2)

    def test_empty_input(self):
        assert worst_case_accuracy({}) == ("none", 0.0)


class TestFlipRate:
    def test_only_correct_clean_predictions_are_counted(self):
        clean = [1, 1, 0, 0]
        perturbed = [0, 1, 1, 0]
        truth = [1, 1, 1, 0]
        # Correct on clean: indices 0, 1, 3. Of those, only index 0 flips.
        assert flip_rate(clean, perturbed, truth) == pytest.approx(1 / 3)

    def test_wrong_clean_prediction_that_changes_is_not_a_flip(self):
        assert flip_rate([0], [1], [1]) == 0.0

    def test_no_correct_clean_predictions(self):
        assert flip_rate([0, 0], [1, 1], [1, 1]) == 0.0

    def test_flip_to_another_wrong_label_counts(self):
        assert flip_rate([1], [2], [1]) == 1.0


class TestConfidenceShift:
    def test_negative_when_confidence_in_true_class_drops(self):
        clean = np.array([[0.1, 0.9], [0.8, 0.2]])
        perturbed = np.array([[0.4, 0.6], [0.6, 0.4]])
        # True class 1 then 0: shifts are -0.3 and -0.2.
        assert confidence_shift(clean, perturbed, [1, 0]) == pytest.approx(-0.25)

    def test_labels_outside_probability_columns_are_skipped(self):
        clean = np.array([[0.5, 0.5]])
        perturbed = np.array([[0.5, 0.5]])
        assert confidence_shift(clean, perturbed, [5]) == 0.0


class TestPerClassRobustness:
    def test_breakdown_per_class(self):
        truth = [0, 0, 1, 1]
        clean = [0, 0, 1, 0]
        perturbed = [0, 1, 1, 0]
        result = per_class_robustness(clean, perturbed, truth, n_classes=2)
        assert result[0]["clean_acc"] == pytest.approx(1.0)
        assert result[0]["perturbed_acc"] == pytest.approx(0.5)
        assert result[0]["flip_rate"] == pytest.approx(0.5)
        assert result[1]["clean_acc"] == pytest.approx(0.5)
        assert result[1]["perturbed_acc"] == pytest.approx(0.5)
        assert result[1]["flip_rate"] == 0.0

    def test_class_with_no_samples_is_all_zero(self):
        result = per_class_robustness([0], [0], [0], n_classes=2)
        assert result[1] == {"clean_acc": 0.0, "perturbed_acc": 0.0, "flip_rate": 0.0}
