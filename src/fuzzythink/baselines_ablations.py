"""Baselines B4-B6 and Ablations (i)-(v) (proposal.pdf Section IV.C & IV.E).

All learned baselines (B5) and Genetic Algorithm tuning (Ablation v) are fitted
STRICTLY on the 20% calibration split (n=464) with zero test-label leakage.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from fuzzythink.features import CalibrationParams, FeatureExtractor
from fuzzythink.fis import MF_PARAMS_V4, RULES_V4, MamdaniFIS


@dataclass
class B5TrainedRouter:
    """Baseline B5: Logistic Regression (mode) + Linear Regression (budget) on (C, U, R)."""

    mode_coef: list[float]
    mode_intercept: float
    mode_threshold: float
    budget_coef: list[float]
    budget_intercept: float
    b_min: int = 256
    b_max: int = 8192
    cal_oof_acc: float = 0.0
    cal_oof_tok: float = 0.0

    def predict_proba(self, c: float, u: float, r: float) -> float:
        z = (
            self.mode_intercept
            + self.mode_coef[0] * c
            + self.mode_coef[1] * u
            + self.mode_coef[2] * r
        )
        z = float(np.clip(z, -30.0, 30.0))
        return 1.0 / (1.0 + math.exp(-z))

    def predict(self, c: float, u: float, r: float) -> tuple[bool, int, float]:
        prob = self.predict_proba(c, u, r)
        should_think = prob >= self.mode_threshold
        raw_b = (
            self.budget_intercept
            + self.budget_coef[0] * c
            + self.budget_coef[1] * u
            + self.budget_coef[2] * r
        )
        budget = int(np.clip(round(raw_b), self.b_min, self.b_max)) if should_think else 0
        return should_think, budget, prob

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> B5TrainedRouter:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def fit_b5_on_calibration(
    cal_records: Sequence[dict[str, Any]],
    calibration: CalibrationParams,
    lam: float = 0.04,
    seed: int = 42,
) -> B5TrainedRouter:
    """Fit B5 (Logistic Regression + Linear Regression on (C, U, R)) on calibration split only."""
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    ext = FeatureExtractor(calibration)
    X_list: list[list[float]] = []
    y_mode_list: list[int] = []
    b1_ok_arr: list[bool] = []
    b2_ok_arr: list[bool] = []
    b1_tok_arr: list[int] = []
    b2_tok_arr: list[int] = []
    b2_think_arr: list[int] = []

    for rec in cal_records:
        tf = ext.extract_text_features(rec["question"])
        u_draft = ext.compute_draft_uncertainty_v2(
            {"mean": rec["draft_mean_h"], "max": rec.get("draft_max_h", rec["draft_mean_h"])}
        )
        X_list.append([tf["c"], u_draft, tf["r"]])
        b1_ok = bool(rec["b1_ok"])
        b2_ok = bool(rec["b2_ok"])
        # Target: System 2 is needed when System 1 fails (especially when System 2 succeeds)
        y_mode_list.append(0 if b1_ok else 1)
        b1_ok_arr.append(b1_ok)
        b2_ok_arr.append(b2_ok)
        b1_tok_arr.append(int(rec["b1_tokens"]))
        b2_tok_arr.append(int(rec["b2_total_tokens"]))
        b2_think_arr.append(int(rec["b2_think_tokens"]))

    X = np.asarray(X_list, dtype=np.float64)
    y_mode = np.asarray(y_mode_list, dtype=np.int64)
    b1_ok_np = np.asarray(b1_ok_arr, dtype=bool)
    b2_ok_np = np.asarray(b2_ok_arr, dtype=bool)
    b1_tok_np = np.asarray(b1_tok_arr, dtype=np.float64)
    b2_tok_np = np.asarray(b2_tok_arr, dtype=np.float64)
    b2_think_np = np.asarray(b2_think_arr, dtype=np.float64)

    # 5-fold OOF probability threshold selection on calibration split
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(X), dtype=np.float64)
    for tr_idx, va_idx in skf.split(X, y_mode):
        clf_cv = LogisticRegression(C=1.0, class_weight="balanced", random_state=seed)
        clf_cv.fit(X[tr_idx], y_mode[tr_idx])
        oof_probs[va_idx] = clf_cv.predict_proba(X[va_idx])[:, 1]

    b2_mean_tok = float(np.mean(b2_tok_np))
    best_thr = 0.50
    best_obj = -1e9
    best_acc = 0.0
    best_tok = b2_mean_tok
    for thr in np.linspace(0.15, 0.85, 71):
        think = oof_probs >= thr
        acc = float(np.mean(np.where(think, b2_ok_np, b1_ok_np)))
        tok = float(np.mean(np.where(think, b2_tok_np + 32.0, b1_tok_np)))
        obj = acc - lam * (tok / max(b2_mean_tok, 1.0))
        if obj > best_obj:
            best_obj = obj
            best_thr = float(thr)
            best_acc = acc
            best_tok = tok

    # Fit final mode classifier on all calibration items
    clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=seed)
    clf.fit(X, y_mode)

    # Fit Linear Regression for continuous thinking budget on calibration items where B2 succeeded
    mask_ok = b2_ok_np & (b2_think_np > 0)
    reg = LinearRegression()
    reg.fit(X[mask_ok], b2_think_np[mask_ok])

    return B5TrainedRouter(
        mode_coef=[round(float(v), 6) for v in clf.coef_[0]],
        mode_intercept=round(float(clf.intercept_[0]), 6),
        mode_threshold=round(best_thr, 4),
        budget_coef=[round(float(v), 6) for v in reg.coef_],
        budget_intercept=round(float(reg.intercept_), 4),
        b_min=256,
        b_max=int(calibration.b_max),
        cal_oof_acc=round(best_acc, 6),
        cal_oof_tok=round(best_tok, 2),
    )


def build_mf_from_ga_genome(genome: Sequence[float]) -> tuple[dict[str, dict[str, tuple[str, tuple[float, ...]]]], float]:
    """Decode a constrained 11-float GA genome into strictly ordered MFs (Rendah < Sedang < Tinggi) + tau.

    Genome layout (all in [0, 1]):
      0: c_mid (center of C Sedang in [0.30, 0.70])
      1: c_half (half-width of C Sedang in [0.15, 0.38])
      2: u_mid (center of U Sedang in [0.25, 0.70])
      3: u_half (half-width of U Sedang in [0.15, 0.38])
      4: r_mid (center of R Sedang in [0.55, 0.80])
      5: r_half (half-width of R Sedang in [0.12, 0.30])
      6: y_pendek (peak of Pendek in [0.06, 0.16])
      7: y_sedang (peak of Sedang in [0.18, 0.38])
      8: y_panjang (peak of Panjang in [0.50, 0.78])
      9: tau_direct (threshold in [0.04, 0.35])
     10: tau_esc (escalation threshold in [0.04, 0.35])
    """
    c_mid = float(np.clip(genome[0], 0.30, 0.70))
    c_half = float(np.clip(genome[1], 0.15, 0.38))
    u_mid = float(np.clip(genome[2], 0.25, 0.70))
    u_half = float(np.clip(genome[3], 0.15, 0.38))
    r_mid = float(np.clip(genome[4], 0.55, 0.80))
    r_half = float(np.clip(genome[5], 0.12, 0.30))

    y_p = float(np.clip(genome[6], 0.06, 0.16))
    y_s = float(np.clip(genome[7], max(y_p + 0.06, 0.18), 0.38))
    y_l = float(np.clip(genome[8], max(y_s + 0.14, 0.50), 0.78))
    tau_direct = float(np.clip(genome[9], 0.04, 0.35))

    def _make_3term(mid: float, half: float) -> dict[str, tuple[str, tuple[float, ...]]]:
        lo = max(0.05, mid - half)
        hi = min(0.95, mid + half)
        rendah_top = max(0.05, lo * 0.8)
        rendah_end = min(0.95, max(lo + 0.12, mid - 0.05))
        tinggi_start = max(0.05, min(hi - 0.12, mid + 0.05))
        tinggi_top = min(0.95, max(hi, tinggi_start + 0.10))
        return {
            "Rendah": ("trap", (0.0, 0.0, round(rendah_top, 4), round(rendah_end, 4))),
            "Sedang": ("tri", (round(lo, 4), round(mid, 4), round(hi, 4))),
            "Tinggi": ("trap", (round(tinggi_start, 4), round(tinggi_top, 4), 1.0, 1.0)),
        }

    mf = {
        "C": _make_3term(c_mid, c_half),
        "U": _make_3term(u_mid, u_half),
        "R": _make_3term(r_mid, r_half),
        "y": {
            "Nol": ("trap", (0.0, 0.0, 0.02, round(min(0.08, y_p - 0.01), 4))),
            "Pendek": ("tri", (round(max(0.03, y_p - 0.045), 4), round(y_p, 4), round(y_p + 0.045, 4))),
            "Sedang": ("tri", (round(max(y_p + 0.02, y_s - 0.08), 4), round(y_s, 4), round(y_s + 0.10, 4))),
            "Panjang": ("tri", (round(max(y_s + 0.08, y_l - 0.18), 4), round(y_l, 4), round(min(0.92, y_l + 0.18), 4))),
            "Sangat Panjang": ("trap", (round(max(y_l + 0.08, 0.78), 4), 0.95, 1.0, 1.0)),
        },
    }
    return mf, round(tau_direct, 4)


def tune_fis_ga_on_calibration(
    cal_records: Sequence[dict[str, Any]],
    calibration: CalibrationParams,
    lam: float = 0.04,
    pop_size: int = 36,
    generations: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Ablation (v): Genetic Algorithm tuning MF parameters & tau strictly on calibration set.

    Fitness = cal_accuracy - lam * (cal_mean_tokens / b2_mean_tokens).
    Enforces strict term ordering Rendah < Sedang < Tinggi throughout evolution.
    """
    ext = FeatureExtractor(calibration)
    c_arr = np.zeros(len(cal_records), dtype=np.float64)
    r_arr = np.zeros(len(cal_records), dtype=np.float64)
    u_draft_arr = np.zeros(len(cal_records), dtype=np.float64)
    u_post_arr = np.zeros(len(cal_records), dtype=np.float64)
    b1_ok_arr = np.zeros(len(cal_records), dtype=bool)
    b2_ok_arr = np.zeros(len(cal_records), dtype=bool)
    b1_tok_arr = np.zeros(len(cal_records), dtype=np.float64)
    b2_tok_arr = np.zeros(len(cal_records), dtype=np.float64)
    b1_capped_arr = np.zeros(len(cal_records), dtype=bool)

    for i, rec in enumerate(cal_records):
        tf = ext.extract_text_features(rec["question"])
        c_arr[i] = tf["c"]
        r_arr[i] = tf["r"]
        u_d = ext.compute_draft_uncertainty_v2(
            {"mean": rec["draft_mean_h"], "max": rec.get("draft_max_h", rec["draft_mean_h"])}
        )
        u_post = ext.compute_post_uncertainty_v2(
            u_draft=u_d,
            ans_stats={
                "mean": rec["ans_mean_h"],
                "p95": rec["ans_p95_h"],
                "max": rec["ans_max_h"],
            },
            s1_tokens=int(rec["b1_tokens"]),
        )
        u_draft_arr[i] = u_d
        u_post_arr[i] = u_post
        b1_ok_arr[i] = bool(rec["b1_ok"])
        b2_ok_arr[i] = bool(rec["b2_ok"])
        b1_tok_arr[i] = float(rec["b1_tokens"])
        b2_tok_arr[i] = float(rec["b2_total_tokens"])
        b1_capped_arr[i] = int(rec["b1_tokens"]) >= calibration.s1_max_tokens

    b2_mean_tok = float(np.mean(b2_tok_arr))

    # Bounds for the 11-gene chromosome
    lows = np.array([0.30, 0.15, 0.25, 0.15, 0.55, 0.12, 0.06, 0.18, 0.50, 0.04, 0.04], dtype=np.float64)
    highs = np.array([0.70, 0.38, 0.70, 0.38, 0.80, 0.30, 0.16, 0.38, 0.78, 0.35, 0.35], dtype=np.float64)

    # Seed population with E004 baseline genome + random perturbations
    seed_genome = np.array([0.50, 0.30, 0.50, 0.30, 0.70, 0.22, 0.095, 0.22, 0.68, 0.075, 0.075], dtype=np.float64)

    def _eval_genome(g: np.ndarray) -> tuple[float, float, float]:
        mf, tau_d = build_mf_from_ga_genome(g)
        tau_e = float(np.clip(g[10], 0.04, 0.35))
        fis = MamdaniFIS(
            b_max=calibration.b_max,
            tau=tau_d,
            grid_points=201,  # fast grid for GA fitness
            mf_params=mf,
            rules=RULES_V4,
            rescale_output=True,
        )
        correct = 0.0
        total_tok = 0.0
        for i in range(len(cal_records)):
            y1 = fis.infer(float(c_arr[i]), float(u_draft_arr[i]), float(r_arr[i])).y_star
            if y1 >= tau_d:
                correct += 1.0 if b2_ok_arr[i] else 0.0
                # Approximate budget-capped tokens on cal
                b_est = max(512.0, y1 * calibration.b_max)
                total_tok += 32.0 + min(b2_tok_arr[i], b_est + 256.0)
            else:
                y2 = fis.infer(float(c_arr[i]), float(u_post_arr[i]), float(r_arr[i])).y_star
                if b1_capped_arr[i] or y2 >= tau_e:
                    correct += 1.0 if b2_ok_arr[i] else 0.0
                    b_est = max(640.0, y2 * calibration.b_max)
                    total_tok += min(b1_tok_arr[i], calibration.s1_max_tokens) + min(b2_tok_arr[i], b_est + 256.0)
                else:
                    correct += 1.0 if b1_ok_arr[i] else 0.0
                    total_tok += b1_tok_arr[i]

        acc = correct / len(cal_records)
        mean_tok = total_tok / len(cal_records)
        fitness = acc - lam * (mean_tok / max(b2_mean_tok, 1.0))
        return fitness, acc, mean_tok

    rng = np.random.default_rng(seed)
    pop = [seed_genome.copy()]
    for _ in range(pop_size - 1):
        if len(pop) < pop_size // 2:
            g = np.clip(seed_genome + rng.normal(0.0, 0.06, size=len(lows)), lows, highs)
        else:
            g = rng.uniform(lows, highs)
        pop.append(g)

    history: list[dict[str, float]] = []
    best_genome = seed_genome.copy()
    best_fit, best_acc, best_tok = _eval_genome(best_genome)

    for gen in range(generations):
        scored = [(_eval_genome(g), g) for g in pop]
        scored.sort(key=lambda item: -item[0][0])
        if scored[0][0][0] > best_fit:
            best_fit, best_acc, best_tok = scored[0][0]
            best_genome = scored[0][1].copy()
        history.append(
            {
                "gen": gen,
                "best_fitness": round(best_fit, 6),
                "best_cal_acc": round(best_acc, 6),
                "best_cal_tok": round(best_tok, 2),
            }
        )

        # Elitism + tournament selection + blend crossover + Gaussian mutation
        elites = [scored[k][1].copy() for k in range(max(2, pop_size // 6))]
        next_pop = list(elites)
        while len(next_pop) < pop_size:
            t1 = min(rng.choice(len(scored), size=3, replace=False))
            t2 = min(rng.choice(len(scored), size=3, replace=False))
            p1, p2 = scored[t1][1], scored[t2][1]
            alpha = rng.uniform(0.0, 1.0, size=len(lows))
            child = alpha * p1 + (1.0 - alpha) * p2
            mut_mask = rng.random(len(lows)) < 0.35
            child[mut_mask] += rng.normal(0.0, 0.04, size=int(np.sum(mut_mask)))
            next_pop.append(np.clip(child, lows, highs))
        pop = next_pop

    best_mf, best_tau_d = build_mf_from_ga_genome(best_genome)
    best_tau_e = round(float(np.clip(best_genome[10], 0.04, 0.35)), 4)

    return {
        "best_genome": [round(float(v), 5) for v in best_genome],
        "mf_params": best_mf,
        "tau_direct": best_tau_d,
        "tau_esc": best_tau_e,
        "cal_fitness": round(best_fit, 6),
        "cal_acc": round(best_acc, 6),
        "cal_mean_tok": round(best_tok, 2),
        "lam": lam,
        "generations": generations,
        "pop_size": pop_size,
        "history": history,
    }
