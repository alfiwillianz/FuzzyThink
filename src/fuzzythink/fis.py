"""Mamdani Fuzzy Inference System (FIS) for FuzzyThink.

Pure NumPy implementation following proposal.pdf Section III.C-III.F,
cross-verified against scikit-fuzzy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

INPUT_TERMS = ("Rendah", "Sedang", "Tinggi")
RISK_TERMS = ("Rendah", "Tinggi")
OUTPUT_TERMS = ("Nol", "Pendek", "Sedang", "Panjang", "Sangat Panjang")

# Table 2: Initial membership function parameters (before tuning)
DEFAULT_MF_PARAMS: dict[str, dict[str, tuple[str, tuple[float, ...]]]] = {
    "C": {
        "Rendah": ("trap", (0.0, 0.0, 0.2, 0.45)),
        "Sedang": ("tri", (0.2, 0.5, 0.8)),
        "Tinggi": ("trap", (0.55, 0.8, 1.0, 1.0)),
    },
    "U": {
        "Rendah": ("trap", (0.0, 0.0, 0.2, 0.45)),
        "Sedang": ("tri", (0.2, 0.5, 0.8)),
        "Tinggi": ("trap", (0.55, 0.8, 1.0, 1.0)),
    },
    "R": {
        "Rendah": ("trap", (0.0, 0.0, 0.3, 0.7)),
        "Tinggi": ("trap", (0.3, 0.7, 1.0, 1.0)),
    },
    "y": {
        "Nol": ("trap", (0.0, 0.0, 0.04, 0.12)),
        "Pendek": ("tri", (0.06, 0.2, 0.34)),
        "Sedang": ("tri", (0.25, 0.45, 0.65)),
        "Panjang": ("tri", (0.5, 0.7, 0.88)),
        "Sangat Panjang": ("trap", (0.75, 0.92, 1.0, 1.0)),
    },
}

# Table 3: Complete 3 x 3 x 2 = 18 monotonic Mamdani rules: (C, U, R) -> y
DEFAULT_RULES: tuple[tuple[str, str, str, str], ...] = (
    # Risk R = Rendah
    ("Rendah", "Rendah", "Rendah", "Nol"),
    ("Rendah", "Sedang", "Rendah", "Nol"),
    ("Rendah", "Tinggi", "Rendah", "Pendek"),
    ("Sedang", "Rendah", "Rendah", "Nol"),
    ("Sedang", "Sedang", "Rendah", "Pendek"),
    ("Sedang", "Tinggi", "Rendah", "Sedang"),
    ("Tinggi", "Rendah", "Rendah", "Pendek"),
    ("Tinggi", "Sedang", "Rendah", "Sedang"),
    ("Tinggi", "Tinggi", "Rendah", "Panjang"),
    # Risk R = Tinggi
    ("Rendah", "Rendah", "Tinggi", "Nol"),
    ("Rendah", "Sedang", "Tinggi", "Pendek"),
    ("Rendah", "Tinggi", "Tinggi", "Sedang"),
    ("Sedang", "Rendah", "Tinggi", "Pendek"),
    ("Sedang", "Sedang", "Tinggi", "Sedang"),
    ("Sedang", "Tinggi", "Tinggi", "Panjang"),
    ("Tinggi", "Rendah", "Tinggi", "Sedang"),
    ("Tinggi", "Sedang", "Tinggi", "Panjang"),
    ("Tinggi", "Tinggi", "Tinggi", "Sangat Panjang"),
)

# E002 Calibration-tuned strictly monotonic 18-rule table:
# Confident low-uncertainty queries (U=Rendah) remain in fast System 1 (Nol),
# reserving System 2 budgets for genuinely uncertain or high-complexity reasoning.
TUNED_RULES: tuple[tuple[str, str, str, str], ...] = (
    # Risk R = Rendah
    ("Rendah", "Rendah", "Rendah", "Nol"),
    ("Rendah", "Sedang", "Rendah", "Nol"),
    ("Rendah", "Tinggi", "Rendah", "Pendek"),
    ("Sedang", "Rendah", "Rendah", "Nol"),
    ("Sedang", "Sedang", "Rendah", "Nol"),
    ("Sedang", "Tinggi", "Rendah", "Sedang"),
    ("Tinggi", "Rendah", "Rendah", "Nol"),
    ("Tinggi", "Sedang", "Rendah", "Pendek"),
    ("Tinggi", "Tinggi", "Rendah", "Panjang"),
    # Risk R = Tinggi
    ("Rendah", "Rendah", "Tinggi", "Nol"),
    ("Rendah", "Sedang", "Tinggi", "Nol"),
    ("Rendah", "Tinggi", "Tinggi", "Sedang"),
    ("Sedang", "Rendah", "Tinggi", "Nol"),
    ("Sedang", "Sedang", "Tinggi", "Pendek"),
    ("Sedang", "Tinggi", "Tinggi", "Panjang"),
    ("Tinggi", "Rendah", "Tinggi", "Nol"),
    ("Tinggi", "Sedang", "Tinggi", "Panjang"),
    ("Tinggi", "Tinggi", "Tinggi", "Sangat Panjang"),
)

RULE_SETS: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    "v1": DEFAULT_RULES,
    "v2": TUNED_RULES,
}

# E004: 3-tier Risk MF (Rendah=chat/fact/science, Sedang=word-math, Tinggi=symbolic-math/code)
MF_PARAMS_V4: dict[str, dict[str, tuple[str, tuple[float, ...]]]] = {
    "C": DEFAULT_MF_PARAMS["C"],
    "U": DEFAULT_MF_PARAMS["U"],
    "R": {
        "Rendah": ("trap", (0.0, 0.0, 0.35, 0.62)),
        "Sedang": ("tri", (0.45, 0.70, 0.90)),
        "Tinggi": ("trap", (0.78, 0.92, 1.0, 1.0)),
    },
    "y": {
        "Nol": ("trap", (0.0, 0.0, 0.02, 0.06)),
        "Pendek": ("tri", (0.05, 0.095, 0.14)),
        "Sedang": ("tri", (0.14, 0.22, 0.32)),
        "Panjang": ("tri", (0.48, 0.68, 0.86)),
        "Sangat Panjang": ("trap", (0.80, 0.95, 1.0, 1.0)),
    },
}

# E004: Complete 3 x 3 x 3 = 27 strictly monotonic Mamdani rules: (C, U, R) -> y
RULES_V4: tuple[tuple[str, str, str, str], ...] = (
    # R = Rendah (chat, short_fact, general science)
    ("Rendah", "Rendah", "Rendah", "Nol"),
    ("Rendah", "Sedang", "Rendah", "Nol"),
    ("Rendah", "Tinggi", "Rendah", "Pendek"),
    ("Sedang", "Rendah", "Rendah", "Nol"),
    ("Sedang", "Sedang", "Rendah", "Nol"),
    ("Sedang", "Tinggi", "Rendah", "Pendek"),
    ("Tinggi", "Rendah", "Rendah", "Nol"),
    ("Tinggi", "Sedang", "Rendah", "Pendek"),
    ("Tinggi", "Tinggi", "Rendah", "Sedang"),
    # R = Sedang (word-problem math -> crisp Pendek budget directly at Stage 1)
    ("Rendah", "Rendah", "Sedang", "Nol"),
    ("Rendah", "Sedang", "Sedang", "Pendek"),
    ("Rendah", "Tinggi", "Sedang", "Pendek"),
    ("Sedang", "Rendah", "Sedang", "Pendek"),
    ("Sedang", "Sedang", "Sedang", "Pendek"),
    ("Sedang", "Tinggi", "Sedang", "Pendek"),
    ("Tinggi", "Rendah", "Sedang", "Pendek"),
    ("Tinggi", "Sedang", "Sedang", "Sedang"),
    ("Tinggi", "Tinggi", "Sedang", "Sedang"),
    # R = Tinggi (symbolic/competition math & code)
    ("Rendah", "Rendah", "Tinggi", "Nol"),
    ("Rendah", "Sedang", "Tinggi", "Pendek"),
    ("Rendah", "Tinggi", "Tinggi", "Panjang"),
    ("Sedang", "Rendah", "Tinggi", "Pendek"),
    ("Sedang", "Sedang", "Tinggi", "Panjang"),
    ("Sedang", "Tinggi", "Tinggi", "Sangat Panjang"),
    ("Tinggi", "Rendah", "Tinggi", "Sedang"),
    ("Tinggi", "Sedang", "Tinggi", "Sangat Panjang"),
    ("Tinggi", "Tinggi", "Tinggi", "Sangat Panjang"),
)

RULE_SETS["v4"] = RULES_V4
MF_SETS: dict[str, dict[str, dict[str, tuple[str, tuple[float, ...]]]]] = {
    "v1": DEFAULT_MF_PARAMS,
    "v2": DEFAULT_MF_PARAMS,
    "v4": MF_PARAMS_V4,
}

# Ablation (ii): Gaussian MFs matching E004 centers & spreads (mean, sigma)
MF_PARAMS_V4_GAUSS: dict[str, dict[str, tuple[str, tuple[float, ...]]]] = {
    "C": {
        "Rendah": ("gauss", (0.0, 0.22)),
        "Sedang": ("gauss", (0.50, 0.16)),
        "Tinggi": ("gauss", (1.0, 0.22)),
    },
    "U": {
        "Rendah": ("gauss", (0.0, 0.22)),
        "Sedang": ("gauss", (0.50, 0.16)),
        "Tinggi": ("gauss", (1.0, 0.22)),
    },
    "R": {
        "Rendah": ("gauss", (0.15, 0.22)),
        "Sedang": ("gauss", (0.70, 0.12)),
        "Tinggi": ("gauss", (1.0, 0.10)),
    },
    "y": {
        "Nol": ("gauss", (0.02, 0.025)),
        "Pendek": ("gauss", (0.095, 0.03)),
        "Sedang": ("gauss", (0.22, 0.06)),
        "Panjang": ("gauss", (0.68, 0.12)),
        "Sangat Panjang": ("gauss", (0.96, 0.08)),
    },
}

MF_SETS["v4_gauss"] = MF_PARAMS_V4_GAUSS

# Ablation (iii): Zero-order Takagi-Sugeno singleton consequents matching v4 output terms
SUGENO0_SINGLETONS: dict[str, float] = {
    "Nol": 0.02,
    "Pendek": 0.095,
    "Sedang": 0.22,
    "Panjang": 0.68,
    "Sangat Panjang": 0.96,
}


def trapmf(x: np.ndarray | float, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Trapezoidal membership function handling vertical shoulder edges safely."""
    arr = np.asarray(x, dtype=np.float64)
    y = np.zeros_like(arr, dtype=np.float64)

    # Rising slope (a, b)
    if b > a:
        mask = (arr > a) & (arr < b)
        y[mask] = (arr[mask] - a) / (b - a)

    # Flat top [b, c]
    y[(arr >= b) & (arr <= c)] = 1.0

    # Falling slope (c, d)
    if d > c:
        mask = (arr > c) & (arr < d)
        y[mask] = (d - arr[mask]) / (d - c)

    return y


def trimf(x: np.ndarray | float, a: float, b: float, c: float) -> np.ndarray:
    """Triangular membership function."""
    return trapmf(x, a, b, b, c)


def gaussmf(x: np.ndarray | float, mean: float, sigma: float) -> np.ndarray:
    """Gaussian membership function exp(-0.5 * ((x - mean) / sigma)^2)."""
    arr = np.asarray(x, dtype=np.float64)
    sig = max(float(sigma), 1e-6)
    return np.exp(-0.5 * ((arr - float(mean)) / sig) ** 2)


def eval_mf(x: np.ndarray | float, mf_type: str, params: tuple[float, ...]) -> np.ndarray:
    """Evaluate a named membership function specification."""
    if mf_type == "trap":
        if len(params) != 4:
            raise ValueError(f"trapmf requires 4 params, got {params}")
        return trapmf(x, *params)
    if mf_type == "tri":
        if len(params) != 3:
            raise ValueError(f"trimf requires 3 params, got {params}")
        return trimf(x, *params)
    if mf_type == "gauss":
        if len(params) != 2:
            raise ValueError(f"gaussmf requires 2 params (mean, sigma), got {params}")
        return gaussmf(x, *params)
    raise ValueError(f"Unsupported membership function type: {mf_type}")


@dataclass(frozen=True)
class FiredRule:
    rule_id: int
    c_term: str
    u_term: str
    r_term: str
    out_term: str
    alpha: float

    @property
    def description(self) -> str:
        return (
            f"R{self.rule_id:02d}: IF C={self.c_term} AND U={self.u_term} "
            f"AND R={self.r_term} THEN Budget={self.out_term}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "c_term": self.c_term,
            "u_term": self.u_term,
            "r_term": self.r_term,
            "out_term": self.out_term,
            "alpha": round(float(self.alpha), 6),
            "description": self.description,
        }


@dataclass
class FISResult:
    c: float
    u: float
    r: float
    memberships: dict[str, dict[str, float]]
    fired_rules: list[FiredRule]
    y_star: float
    raw_budget: int
    budget: int
    should_think: bool
    tau: float
    b_max: int
    y_grid: np.ndarray = field(repr=False)
    mu_agg: np.ndarray = field(repr=False)

    def to_dict(self, include_curve: bool = False, curve_points: int = 101) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "c": round(float(self.c), 6),
            "u": round(float(self.u), 6),
            "r": round(float(self.r), 6),
            "memberships": {
                var: {k: round(float(v), 6) for k, v in terms.items()}
                for var, terms in self.memberships.items()
            },
            "fired_rules": [rule.to_dict() for rule in self.fired_rules],
            "y_star": round(float(self.y_star), 6),
            "raw_budget": int(self.raw_budget),
            "budget": int(self.budget),
            "should_think": bool(self.should_think),
            "tau": float(self.tau),
            "b_max": int(self.b_max),
        }
        if include_curve:
            idx = np.linspace(0, len(self.y_grid) - 1, curve_points).astype(int)
            payload["curve"] = {
                "y": [round(float(v), 4) for v in self.y_grid[idx]],
                "mu_agg": [round(float(v), 4) for v in self.mu_agg[idx]],
            }
        return payload


class MamdaniFIS:
    """Three-input Mamdani (or zero-order Sugeno) FIS for continuous thinking budget control."""

    def __init__(
        self,
        b_max: int = 8192,
        tau: float = 0.12,
        grid_points: int = 2001,
        mf_params: dict[str, dict[str, tuple[str, tuple[float, ...]]]] | None = None,
        rules: tuple[tuple[str, str, str, str], ...] | None = None,
        rule_set: str = "v1",
        rescale_output: bool = False,
        inference_mode: str = "mamdani",
        sugeno_singletons: dict[str, float] | None = None,
    ) -> None:
        self.b_max = int(b_max)
        self.tau = float(tau)
        self.grid_points = int(grid_points)
        self.mf_params = (
            mf_params if mf_params is not None else MF_SETS.get(rule_set, DEFAULT_MF_PARAMS)
        )
        self.rules = rules if rules is not None else RULE_SETS.get(rule_set, DEFAULT_RULES)
        self.rescale_output = bool(rescale_output)
        if inference_mode not in ("mamdani", "sugeno0"):
            raise ValueError(f"Unsupported inference_mode: {inference_mode}")
        self.inference_mode = inference_mode
        self.sugeno_singletons = sugeno_singletons or SUGENO0_SINGLETONS

        self.y_grid = np.linspace(0.0, 1.0, self.grid_points, dtype=np.float64)
        self._out_mfs: dict[str, np.ndarray] = {
            term: eval_mf(self.y_grid, mf_type, params)
            for term, (mf_type, params) in self.mf_params["y"].items()
        }
        self._y_min = 0.0
        self._y_max = 1.0
        if self.rescale_output:
            self._y_min = self._raw_centroid(0.0, 0.0, 0.0)
            self._y_max = self._raw_centroid(1.0, 1.0, 1.0)

    def _raw_centroid(self, c: float, u: float, r: float) -> float:
        memberships = self.fuzzify(c, u, r)
        if self.inference_mode == "sugeno0":
            num = 0.0
            den = 0.0
            for c_term, u_term, r_term, out_term in self.rules:
                alpha = min(
                    memberships["C"][c_term],
                    memberships["U"][u_term],
                    memberships["R"][r_term],
                )
                if alpha > 0.0:
                    num += alpha * float(self.sugeno_singletons[out_term])
                    den += alpha
            return num / den if den > 0.0 else 0.0

        mu_agg = np.zeros_like(self.y_grid, dtype=np.float64)
        for c_term, u_term, r_term, out_term in self.rules:
            alpha = min(
                memberships["C"][c_term],
                memberships["U"][u_term],
                memberships["R"][r_term],
            )
            if alpha > 0.0:
                mu_agg = np.maximum(mu_agg, np.minimum(alpha, self._out_mfs[out_term]))
        denom = float(np.trapezoid(mu_agg, self.y_grid))
        return (
            float(np.trapezoid(self.y_grid * mu_agg, self.y_grid) / denom) if denom > 0.0 else 0.0
        )

    def fuzzify(self, c: float, u: float, r: float) -> dict[str, dict[str, float]]:
        c_val = float(np.clip(c, 0.0, 1.0))
        u_val = float(np.clip(u, 0.0, 1.0))
        r_val = float(np.clip(r, 0.0, 1.0))

        return {
            "C": {
                term: float(eval_mf(c_val, mf_type, params))
                for term, (mf_type, params) in self.mf_params["C"].items()
            },
            "U": {
                term: float(eval_mf(u_val, mf_type, params))
                for term, (mf_type, params) in self.mf_params["U"].items()
            },
            "R": {
                term: float(eval_mf(r_val, mf_type, params))
                for term, (mf_type, params) in self.mf_params["R"].items()
            },
        }

    def infer(self, c: float, u: float, r: float) -> FISResult:
        c_val = float(np.clip(c, 0.0, 1.0))
        u_val = float(np.clip(u, 0.0, 1.0))
        r_val = float(np.clip(r, 0.0, 1.0))

        memberships = self.fuzzify(c_val, u_val, r_val)
        mu_agg = np.zeros_like(self.y_grid, dtype=np.float64)
        fired_rules: list[FiredRule] = []

        for idx, (c_term, u_term, r_term, out_term) in enumerate(self.rules, start=1):
            alpha = min(
                memberships["C"][c_term],
                memberships["U"][u_term],
                memberships["R"][r_term],
            )
            if alpha > 0.0:
                fired_rules.append(
                    FiredRule(
                        rule_id=idx,
                        c_term=c_term,
                        u_term=u_term,
                        r_term=r_term,
                        out_term=out_term,
                        alpha=alpha,
                    )
                )
                clipped = np.minimum(alpha, self._out_mfs[out_term])
                mu_agg = np.maximum(mu_agg, clipped)

        fired_rules.sort(key=lambda rule: (-rule.alpha, rule.rule_id))

        if self.inference_mode == "sugeno0":
            num = sum(r.alpha * float(self.sugeno_singletons[r.out_term]) for r in fired_rules)
            den = sum(r.alpha for r in fired_rules)
            y_raw = float(num / den) if den > 0.0 else 0.0
        else:
            denom = float(np.trapezoid(mu_agg, self.y_grid))
            if denom > 0.0:
                y_raw = float(np.trapezoid(self.y_grid * mu_agg, self.y_grid) / denom)
            else:
                y_raw = 0.0

        if self.rescale_output and self._y_max > self._y_min + 1e-9:
            y_star = float(np.clip((y_raw - self._y_min) / (self._y_max - self._y_min), 0.0, 1.0))
        else:
            y_star = y_raw

        raw_budget = int(round(y_star * self.b_max))
        should_think = y_star >= self.tau
        budget = raw_budget if should_think else 0

        return FISResult(
            c=c_val,
            u=u_val,
            r=r_val,
            memberships=memberships,
            fired_rules=fired_rules,
            y_star=y_star,
            raw_budget=raw_budget,
            budget=budget,
            should_think=should_think,
            tau=self.tau,
            b_max=self.b_max,
            y_grid=self.y_grid,
            mu_agg=mu_agg,
        )

    def output_mf_curves(self, curve_points: int = 101) -> dict[str, Any]:
        idx = np.linspace(0, len(self.y_grid) - 1, curve_points).astype(int)
        return {
            "y": [round(float(v), 4) for v in self.y_grid[idx]],
            "terms": {
                term: [round(float(v), 4) for v in vals[idx]]
                for term, vals in self._out_mfs.items()
            },
        }
