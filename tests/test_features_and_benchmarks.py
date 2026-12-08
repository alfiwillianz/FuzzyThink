"""Unit tests for lexical/domain features, entropy, calibration, and benchmark graders."""

from __future__ import annotations

import math

import pytest

from fuzzythink.benchmarks import (
    bootstrap_ci,
    extract_last_boxed,
    extract_predicted_answer,
    grade_answer,
    mcnemar_test,
    pareto_auc,
)
from fuzzythink.features import (
    CalibrationParams,
    FeatureExtractor,
    classify_domain_risk,
    compute_sequence_entropy,
    compute_token_entropy,
)


def test_domain_risk_scores() -> None:
    score, label, _ = classify_domain_risk("Berapa 2+3?")
    assert score <= 0.25 and label == "trivial_arithmetic"

    score, label, _ = classify_domain_risk("Solve the quadratic equation $x^2 - 5x + 6 = 0$.")
    assert score == 1.0 and label == "math"

    score, label, _ = classify_domain_risk("Write a Python function to perform binary search.")
    assert score == 0.9 and label == "code"

    score, label, _ = classify_domain_risk(
        "Explain the role of photosynthesis in a biology ecosystem."
    )
    assert score == 0.8 and label == "logic_science"

    score, label, _ = classify_domain_risk("What is the capital of France?")
    assert score == 0.3 and label == "short_fact"

    score, label, _ = classify_domain_risk("Hello, how is your day going?")
    assert score == 0.1 and label == "conversation"


def test_entropy_computation() -> None:
    # Deterministic distribution: p=1 -> H=0
    assert compute_token_entropy({"a": 0.0}) == pytest.approx(0.0, abs=1e-9)
    # Uniform over 4 tokens: H = ln(4)
    lp = math.log(0.25)
    assert compute_token_entropy({"a": lp, "b": lp, "c": lp, "d": lp}) == pytest.approx(
        math.log(4), abs=1e-6
    )
    seq_h = compute_sequence_entropy([{"a": 0.0}, {"a": lp, "b": lp, "c": lp, "d": lp}])
    assert seq_h == pytest.approx(math.log(4) / 2.0, abs=1e-6)


def test_calibration_fit_and_extractor() -> None:
    queries = [
        "Hi there",
        "What is the capital of Japan?",
        "Tom has 12 apples and buys 5 more. How many apples does he have?",
        "Prove that if n is an integer and n^2 is even, then n is even.",
        "Find the sum of all positive integers k such that \\frac{k^2 + 3}{k - 1} is an integer.",
    ]
    entropies = [0.05, 0.12, 0.25, 0.45, 0.68]
    cal = CalibrationParams.fit(queries, entropies, correct_nothink_entropies=[0.05, 0.12, 0.25])
    ext = FeatureExtractor(cal)

    f_easy = ext.extract_text_features("Hi there")
    f_hard = ext.extract_text_features(queries[-1])
    assert 0.0 <= f_easy["c"] < f_hard["c"] <= 1.0
    assert f_easy["r"] == 0.1
    assert f_hard["r"] == 1.0


def test_answer_extraction_and_grading() -> None:
    assert extract_last_boxed("Some work \\boxed{\\frac{3}{4}} done") == "\\frac{3}{4}"
    assert extract_predicted_answer("Therefore the answer is \\boxed{B}.", "arc_easy") == "B"
    assert grade_answer("B", "b", "arc_easy") is True
    assert grade_answer("0.75", "\\frac{3}{4}", "math500") is True
    assert grade_answer("\\dfrac{6}{8}", "3/4", "math500") is True
    assert grade_answer("042", "42", "aime2024") is True
    assert grade_answer("1,250", "1250", "gsm8k") is True
    assert grade_answer("12", "13", "gsm8k") is False


def test_statistical_helpers() -> None:
    mc = mcnemar_test([True, True, False, False, True], [True, False, True, True, True])
    assert mc["n"] == 5
    assert mc["n10_a_only"] == 1
    assert mc["n01_b_only"] == 2
    assert 0.0 <= mc["p_value"] <= 1.0

    ci = bootstrap_ci([10.0, 12.0, 14.0, 16.0, 18.0], n_boot=200, seed=42)
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]

    auc = pareto_auc([(100, 0.5), (500, 0.8), (1000, 0.9)], max_tokens=1000)
    assert 0.5 < auc < 1.0
