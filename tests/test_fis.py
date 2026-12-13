"""Unit tests for Mamdani FIS: proposal Section III.F verification + scikit-fuzzy cross-check."""

from __future__ import annotations

import numpy as np
import pytest
import skfuzzy as fuzz
from skfuzzy import control as ctrl

from fuzzythink.fis import DEFAULT_RULES, MamdaniFIS


def _build_skfuzzy_system() -> ctrl.ControlSystemSimulation:
    c_var = ctrl.Antecedent(np.linspace(0.0, 1.0, 2001), "C")
    u_var = ctrl.Antecedent(np.linspace(0.0, 1.0, 2001), "U")
    r_var = ctrl.Antecedent(np.linspace(0.0, 1.0, 2001), "R")
    y_var = ctrl.Consequent(np.linspace(0.0, 1.0, 2001), "y", defuzzify_method="centroid")

    for var in (c_var, u_var):
        var["Rendah"] = fuzz.trapmf(var.universe, [0.0, 0.0, 0.2, 0.45])
        var["Sedang"] = fuzz.trimf(var.universe, [0.2, 0.5, 0.8])
        var["Tinggi"] = fuzz.trapmf(var.universe, [0.55, 0.8, 1.0, 1.0])

    r_var["Rendah"] = fuzz.trapmf(r_var.universe, [0.0, 0.0, 0.3, 0.7])
    r_var["Tinggi"] = fuzz.trapmf(r_var.universe, [0.3, 0.7, 1.0, 1.0])

    y_var["Nol"] = fuzz.trapmf(y_var.universe, [0.0, 0.0, 0.04, 0.12])
    y_var["Pendek"] = fuzz.trimf(y_var.universe, [0.06, 0.2, 0.34])
    y_var["Sedang"] = fuzz.trimf(y_var.universe, [0.25, 0.45, 0.65])
    y_var["Panjang"] = fuzz.trimf(y_var.universe, [0.5, 0.7, 0.88])
    y_var["Sangat Panjang"] = fuzz.trapmf(y_var.universe, [0.75, 0.92, 1.0, 1.0])

    rules = [
        ctrl.Rule(c_var[c_t] & u_var[u_t] & r_var[r_t], y_var[o_t])
        for c_t, u_t, r_t, o_t in DEFAULT_RULES
    ]
    return ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))


def test_proposal_section_3f_examples() -> None:
    fis = MamdaniFIS(b_max=8192, tau=0.12, grid_points=2001)

    # Example 1: probability word problem C=0.62, U=0.48, R=0.85 -> y* ~= 0.531, B ~= 4347
    res1 = fis.infer(c=0.62, u=0.48, r=0.85)
    assert res1.memberships["C"]["Sedang"] == pytest.approx(0.60, abs=1e-6)
    assert res1.memberships["C"]["Tinggi"] == pytest.approx(0.28, abs=1e-6)
    assert res1.memberships["U"]["Sedang"] == pytest.approx(0.933333, abs=1e-3)
    assert res1.memberships["R"]["Tinggi"] == pytest.approx(1.0, abs=1e-6)
    assert len(res1.fired_rules) == 2
    assert res1.y_star == pytest.approx(0.531, abs=0.002)
    assert abs(res1.budget - 4347) <= 10
    assert res1.should_think is True

    # Example 2: "Berapa 2+3?" C=0.05, U=0.10, R=0.20 -> y* ~= 0.043 < tau=0.12
    res2 = fis.infer(c=0.05, u=0.10, r=0.20)
    assert len(res2.fired_rules) == 1
    assert res2.fired_rules[0].out_term == "Nol"
    assert res2.fired_rules[0].alpha == pytest.approx(1.0, abs=1e-6)
    assert res2.y_star == pytest.approx(0.043, abs=0.002)
    assert res2.should_think is False
    assert res2.budget == 0


def test_cross_check_against_scikit_fuzzy() -> None:
    fis = MamdaniFIS(b_max=8192, tau=0.12, grid_points=2001)
    sim = _build_skfuzzy_system()

    rng = np.random.default_rng(42)
    test_points = [
        (0.05, 0.10, 0.20),
        (0.62, 0.48, 0.85),
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        (0.5, 0.5, 0.5),
        (0.25, 0.75, 0.35),
        (0.85, 0.15, 0.90),
    ] + [tuple(rng.uniform(0.0, 1.0, size=3).tolist()) for _ in range(25)]

    max_diff = 0.0
    for c_val, u_val, r_val in test_points:
        ours = fis.infer(c_val, u_val, r_val).y_star
        sim.input["C"] = c_val
        sim.input["U"] = u_val
        sim.input["R"] = r_val
        sim.compute()
        ref = float(sim.output["y"])
        diff = abs(ours - ref)
        max_diff = max(max_diff, diff)
        assert diff < 1e-3, f"Mismatch at ({c_val}, {u_val}, {r_val}): ours={ours} vs skfuzzy={ref}"

    assert max_diff < 1e-3


def test_monotonicity() -> None:
    """Rule table is strictly monotonic and centroid surface increases monotonically up to <0.01 geometry tolerance."""
    from fuzzythink.fis import INPUT_TERMS, OUTPUT_TERMS, RISK_TERMS

    term_rank = {t: i for i, t in enumerate(OUTPUT_TERMS)}
    rule_map = {(c, u, r): term_rank[o] for c, u, r, o in DEFAULT_RULES}
    for r_idx, r_t in enumerate(RISK_TERMS):
        for c_idx, c_t in enumerate(INPUT_TERMS):
            for u_idx, u_t in enumerate(INPUT_TERMS):
                val = rule_map[(c_t, u_t, r_t)]
                if c_idx + 1 < len(INPUT_TERMS):
                    assert val <= rule_map[(INPUT_TERMS[c_idx + 1], u_t, r_t)]
                if u_idx + 1 < len(INPUT_TERMS):
                    assert val <= rule_map[(c_t, INPUT_TERMS[u_idx + 1], r_t)]
                if r_idx + 1 < len(RISK_TERMS):
                    assert val <= rule_map[(c_t, u_t, RISK_TERMS[r_idx + 1])]

    fis = MamdaniFIS(b_max=8192, tau=0.12, grid_points=2001)
    grid = np.linspace(0.0, 1.0, 21)
    for u_val in (0.1, 0.5, 0.9):
        for r_val in (0.1, 0.5, 0.9):
            ys = [fis.infer(float(c_val), u_val, r_val).y_star for c_val in grid]
            assert all(ys[i] <= ys[i + 1] + 0.01 for i in range(len(ys) - 1))
            assert ys[0] < ys[-1]


def test_ablation_gauss_sugeno_and_ga_genome() -> None:
    from fuzzythink.baselines_ablations import B5TrainedRouter, build_mf_from_ga_genome
    from fuzzythink.fis import MF_PARAMS_V4_GAUSS, RULES_V4

    f_gauss = MamdaniFIS(mf_params=MF_PARAMS_V4_GAUSS, rules=RULES_V4, rescale_output=True)
    f_sugeno = MamdaniFIS(rule_set="v4", rescale_output=True, inference_mode="sugeno0")

    for fis_obj in (f_gauss, f_sugeno):
        assert fis_obj.infer(0.0, 0.0, 0.0).y_star == pytest.approx(0.0, abs=1e-6)
        assert fis_obj.infer(1.0, 1.0, 1.0).y_star == pytest.approx(1.0, abs=1e-6)
        assert 0.0 < fis_obj.infer(0.5, 0.5, 0.7).y_star < 1.0

    # Verify GA genome produces strictly ordered MFs (Rendah < Sedang < Tinggi)
    mf, tau = build_mf_from_ga_genome([0.55, 0.25, 0.60, 0.20, 0.70, 0.20, 0.09, 0.22, 0.68, 0.08, 0.15])
    assert 0.04 <= tau <= 0.35
    for var in ("C", "U", "R"):
        assert mf[var]["Rendah"][1][2] < mf[var]["Sedang"][1][1] < mf[var]["Tinggi"][1][1]

    b5 = B5TrainedRouter([2.0, 1.5, 1.0], -2.5, 0.5, [3000.0, 200.0, 100.0], 200.0)
    think_lo, b_lo, _ = b5.predict(0.05, 0.05, 0.1)
    think_hi, b_hi, _ = b5.predict(0.9, 0.9, 1.0)
    assert think_lo is False and b_lo == 0
    assert think_hi is True and 256 <= b_hi <= 8192


def test_v4_27_rule_monotonicity_and_full_range_rescale() -> None:
    """E004 27-rule 3-tier-Risk Mamdani FIS is strictly monotonic and spans full [0, B_max]."""
    from fuzzythink.fis import RULES_V4

    order = {"Nol": 0, "Pendek": 1, "Sedang": 2, "Panjang": 3, "Sangat Panjang": 4}
    rule_map = {(c, u, r): order[o] for c, u, r, o in RULES_V4}
    terms = ("Rendah", "Sedang", "Tinggi")
    assert len(RULES_V4) == 27
    for r in terms:
        for u in terms:
            assert (
                rule_map[("Rendah", u, r)]
                <= rule_map[("Sedang", u, r)]
                <= rule_map[("Tinggi", u, r)]
            )
    for r in terms:
        for c in terms:
            assert (
                rule_map[(c, "Rendah", r)]
                <= rule_map[(c, "Sedang", r)]
                <= rule_map[(c, "Tinggi", r)]
            )
    for c in terms:
        for u in terms:
            assert (
                rule_map[(c, u, "Rendah")]
                <= rule_map[(c, u, "Sedang")]
                <= rule_map[(c, u, "Tinggi")]
            )

    fis = MamdaniFIS(b_max=8192, tau=0.075, rule_set="v4", rescale_output=True)
    lo = fis.infer(0.0, 0.0, 0.0)
    hi = fis.infer(1.0, 1.0, 1.0)
    assert lo.y_star == 0.0
    assert lo.budget == 0
    assert abs(hi.y_star - 1.0) < 1e-6
    assert hi.budget == 8192
