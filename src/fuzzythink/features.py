"""Feature extraction and calibration for FuzzyThink (Section III.B).

Computes:
- Query Complexity C from four lexical features (f1..f4) normalized via calibration 5th-95th percentiles.
- Draft Uncertainty U from top-20 token logprobs entropy on the k=32 /no_think draft.
- Domain Risk R via keyword and regex rubric (math 1.0, code 0.9, logic/science 0.8, short fact 0.3, chat 0.1).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Reasoning cue phrases (English + Indonesian) for f3
REASONING_CUES_RE = re.compile(
    r"\b("
    r"prove|proof|show that|demonstrate|derive|deduce|verify|"
    r"how many|how much|find|determine|calculate|compute|evaluate|solve|"
    r"simplify|factor|maximize|minimize|probability|expected value|remainder|"
    r"what is the value|what is the sum|what is the product|what is the number|"
    r"explain why|compare|analyze|optimize|algorithm|complexity|"
    r"buktikan|berapa banyak|berapa|tentukan|hitung|carilah|cari nilai|"
    r"selesaikan|sederhanakan|peluang|probabilitas|maksimum|minimum|"
    r"jelaskan mengapa|tunjukkan bahwa|turunkan"
    r")\b",
    re.IGNORECASE,
)

# Conditional / constraint clauses (English + Indonesian) for f4
CONDITION_CLAUSES_RE = re.compile(
    r"\b("
    r"if|unless|provided|assuming|suppose|given that|given|such that|"
    r"when|whenever|where|whereas|while|although|and|or|then|only if|"
    r"satisfies|satisfying|subject to|for all|for every|there exists|"
    r"jika|apabila|bila|andaikan|misalkan|dengan syarat|sedemikian sehingga|"
    r"ketika|dimana|di mana|dan|atau|maka|untuk setiap|terdapat"
    r")\b",
    re.IGNORECASE,
)

# Numbers and math operators for f2
MATH_NUM_OP_RE = re.compile(
    r"(?:"
    r"\\(?:frac|dfrac|tfrac|sqrt|sum|prod|int|lim|sin|cos|tan|log|ln|binom|choose|cdot|times|div|le|ge|neq|approx|equiv|pmod|mod)\b"
    r"|\d+(?:\.\d+)?"
    r"|[+\-*/=^<>%∑∏∫√≤≥≠±×÷]"
    r")"
)

# Domain classification patterns (highest matching score wins)
# Proposal Section III.B:
# matematika 1.0; kode 0.9; logika atau sains 0.8; fakta singkat 0.3; percakapan 0.1
DOMAIN_PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "math",
        1.0,
        re.compile(
            r"(?:"
            r"\\(?:frac|dfrac|sqrt|sum|int|binom|left|right|begin\{|pi|theta|alpha|beta|sigma|infty)"
            r"|\$[^$]+\$"
            r"|\b(?:equation|polynomial|quadratic|integral|derivative|matrix|matrices|eigenvalue|"
            r"triangle|circle|polygon|radius|diameter|area|perimeter|volume|angle|hypotenuse|"
            r"prime|divisor|modulo|mod|gcd|lcm|factorial|permutation|combination|probability|"
            r"arithmetic|geometric|sequence|series|inequality|logarithm|exponent|algebra|"
            r"trigonometry|calculus|integer|integers|rational|real number|complex number|"
            r"fraction|ratio|percent|percentage|average|median|mean|variance|digit|digits|"
            r"persamaan|polinomial|kuadrat|segitiga|lingkaran|peluang|bilangan bulat|aritmetika|geometri|matematika)\b"
            r"|\b\d+\s*[+\-*/^=]\s*\d+\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "code",
        0.9,
        re.compile(
            r"(?:"
            r"```"
            r"|\b(?:python|javascript|typescript|java|c\+\+|rust|golang|sql|bash|regex|"
            r"function|def\s+\w+|class\s+\w+|import\s+\w+|return\s+|debug|refactor|compile|"
            r"runtime|stack trace|exception|traceback|binary search|dynamic programming|"
            r"linked list|hash map|api|endpoint|dockerfile|kubernetes|async|await|"
            r"kode|pemrograman|fungsi|algoritma|kueri sql)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "logic_science",
        0.8,
        re.compile(
            r"(?:"
            r"\b(?:physics|chemistry|biology|genetics|quantum|thermodynamics|velocity|acceleration|"
            r"force|momentum|energy|circuit|voltage|resistance|molecule|chemical|reaction|molar|"
            r"enzyme|mitosis|meiosis|ecosystem|photosynthesis|gravity|magnetic|wavelength|frequency|"
            r"experiment|hypothesis|variable|control group|syllogism|paradox|deduce|logical|"
            r"knight and knave|truth table|proposition|contradiction|inference|"
            r"fisika|kimia|biologi|eksperimen|hipotesis|logika|silogisme|gravitasi|molekul|reaksi)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "short_fact",
        0.3,
        re.compile(
            r"(?:"
            r"\b(?:who is|who was|what is the capital|when was|where is|which of the following|"
            r"define|meaning of|stands for|named after|discovered|invented|president of|"
            r"capital of|largest|smallest|longest|tallest|year did|true or false|"
            r"siapa|ibu kota|kapan|di mana|apa arti|definisi|manakah yang)\b"
            r"|\([A-D]\)|\b[A-D]\.\s"
            r")",
            re.IGNORECASE,
        ),
    ),
)

# Simple trivial arithmetic detector (e.g., "What is 2 + 3?" or "Berapa 2+3?")
TRIVIAL_ARITHMETIC_RE = re.compile(
    r"^\s*(?:what\s+is|berapa|hitung|calculate|compute)?\s*\d{1,3}\s*[+\-*]\s*\d{1,3}\s*\??\s*$",
    re.IGNORECASE,
)


# LaTeX / symbolic math density regex for v2 complexity feature f_latex
LATEX_SYMBOL_RE = re.compile(r"\$|\\[a-zA-Z]+|[\^_{}]")

# Symbolic / competition math detector separating symbolic math (1.0) from word-problem arithmetic (0.70)
SYMBOLIC_MATH_RE = re.compile(
    r"(?:"
    r"\$"
    r"|\\(?:frac|dfrac|tfrac|sqrt|sum|prod|int|binom|left|right|pi|theta|alpha|beta|sigma|infty|begin)"
    r"|\b(?:polynomial|matrix|matrices|integral|derivative|eigenvalue|modulo|mod|divisor|prime|"
    r"triangle|circle|polygon|angle|sequence|series|inequality|logarithm|algebra|geometry|"
    r"trigonometry|calculus|integer|integers|rational|real number|complex number|prove|proof)\b"
    r")",
    re.IGNORECASE,
)


def extract_raw_lexical_features(query: str) -> dict[str, float]:
    """Compute raw unnormalized lexical features f1..f4 + f_latex (Section III.B & E002)."""
    text = query.strip()
    # Approximate token count via word/punctuation chunks (tokenizer-independent, fast <0.1ms)
    approx_tokens = re.findall(r"\\[a-zA-Z]+|\w+|[^\w\s]", text)
    f1 = math.log1p(len(approx_tokens))
    f2 = float(len(MATH_NUM_OP_RE.findall(text)))
    f3 = float(len(REASONING_CUES_RE.findall(text)))
    f4 = float(len(CONDITION_CLAUSES_RE.findall(text)))
    f_latex = math.log1p(len(LATEX_SYMBOL_RE.findall(text)))
    return {
        "f1_log_len": f1,
        "f2_math_ops": f2,
        "f3_reasoning_cues": f3,
        "f4_conditions": f4,
        "f_latex": f_latex,
        "approx_tokens": float(len(approx_tokens)),
    }


def classify_domain_risk_v2(query: str) -> tuple[float, str, list[str]]:
    """Refined domain risk rubric (E002): separates symbolic math (1.0) from arithmetic word problems (0.70)."""
    score, label, matches = classify_domain_risk(query)
    if label == "math":
        if SYMBOLIC_MATH_RE.search(query):
            return 1.0, "math_symbolic", matches
        return 0.70, "math_word", matches
    if label == "logic_science":
        return 0.55, "logic_science", matches
    return score, label, matches


def classify_domain_risk(query: str) -> tuple[float, str, list[str]]:
    """Return (risk_score, domain_label, matched_snippets) per Section III.B."""
    text = query.strip()
    if TRIVIAL_ARITHMETIC_RE.match(text):
        return 0.2, "trivial_arithmetic", [text]

    # Check if multi-choice science/fact question without math expressions
    best_score = 0.1
    best_label = "conversation"
    best_matches: list[str] = []

    for label, score, pattern in DOMAIN_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            # For math word problems without equations (e.g., GSM8K): numbers + reasoning cue
            best_score = score
            best_label = label
            best_matches = [str(m) for m in matches[:6]]
            break

    # Secondary check: word problems with >=2 numbers and money/units/quantity question -> math (1.0)
    if best_label in ("conversation", "short_fact"):
        nums = re.findall(r"\b\d+(?:\.\d+)?\b", text)
        has_math_word_cue = bool(
            re.search(
                r"\b(?:how many|how much|total|altogether|remaining|left over|spent|earned|"
                r"each|per|times as many|twice|half|third|quarter|dollars|cents|minutes|hours|"
                r"miles|kilometers|meters|pounds|kilograms|cost|price|profit|discount|"
                r"berapa banyak|seluruhnya|sisa|total|harga|rupiah|menit|jam)\b",
                text,
                re.IGNORECASE,
            )
        )
        if len(nums) >= 2 and has_math_word_cue:
            return 1.0, "math", nums[:6]

    return best_score, best_label, best_matches


def compute_token_entropy(top_logprobs: dict[str, float] | Sequence[float]) -> float:
    """Compute Shannon entropy H_t = -sum_{v in top-k} p(v) * ln(p(v)) from natural logprobs."""
    if isinstance(top_logprobs, dict):
        vals = list(top_logprobs.values())
    else:
        vals = list(top_logprobs)
    if not vals:
        return 0.0
    lps = np.asarray(vals, dtype=np.float64)
    # Guard against numerical underflow or >0 rounding noise
    lps = np.minimum(lps, 0.0)
    probs = np.exp(lps)
    # Use raw probabilities from top-20 logprobs as in Equation (2):
    # H_t = -sum_{v in top-20} p_t(v) log p_t(v)
    mask = probs > 1e-12
    if not np.any(mask):
        return 0.0
    return float(-np.sum(probs[mask] * np.log(probs[mask])))


def compute_sequence_entropy(
    token_top_logprobs: Sequence[dict[str, float] | Sequence[float] | None],
) -> float:
    """Mean token entropy over a generated sequence (Equation 3)."""
    valid_steps = [step for step in token_top_logprobs if step]
    if not valid_steps:
        return 0.0
    entropies = [compute_token_entropy(step) for step in valid_steps]
    return float(np.mean(entropies))


def compute_entropy_stats(
    token_top_logprobs: Sequence[dict[str, float] | Sequence[float] | None],
) -> dict[str, float]:
    """Return mean, p95, and max token Shannon entropy over a generated sequence."""
    valid_steps = [step for step in token_top_logprobs if step]
    if not valid_steps:
        return {"mean": 0.0, "p95": 0.0, "max": 0.0}
    entropies = np.asarray([compute_token_entropy(step) for step in valid_steps], dtype=np.float64)
    return {
        "mean": float(np.mean(entropies)),
        "p95": float(np.percentile(entropies, 95)),
        "max": float(np.max(entropies)),
    }


def percentile_norm(value: float, p05: float, p95: float) -> float:
    """Normalize value to [0, 1] using 5th and 95th percentiles, clipped to [0, 1]."""
    if p95 <= p05 + 1e-12:
        return 0.0 if value <= p05 else 1.0
    return float(np.clip((value - p05) / (p95 - p05), 0.0, 1.0))


@dataclass
class CalibrationParams:
    """5th/95th percentile normalization bounds and thresholds fit on calibration split only."""

    f1_p05: float = 1.60
    f1_p95: float = 5.20
    f2_p05: float = 0.0
    f2_p95: float = 18.0
    f3_p05: float = 0.0
    f3_p95: float = 3.0
    f4_p05: float = 0.0
    f4_p95: float = 6.0
    entropy_p05: float = 0.02
    entropy_p95: float = 0.75
    weights: list[float] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])
    tau: float = 0.12
    theta: float = 0.55
    b_max: int = 8192
    draft_tokens: int = 32
    escalation_min_budget: int = 2048
    normalize_risk: bool = False
    r_p05: float = 0.1
    r_p95: float = 1.0
    # E002 tuned two-stage Mamdani FIS parameters (backward-compatible defaults for v1)
    feature_mode: str = "v1"  # "v1" (E001) or "v2" (E002 tuned)
    rule_set: str = "v1"  # "v1" (DEFAULT_RULES) or "v2" (TUNED_RULES)
    rescale_output: bool = False
    fl_p05: float = 0.0
    fl_p95: float = 3.0
    v2_c_weights: list[float] = field(default_factory=lambda: [0.40, 0.35, 0.25])
    draft_max_p05: float = 0.20
    draft_max_p95: float = 1.60
    ans_mean_p05: float = 0.015
    ans_mean_p95: float = 0.18
    ans_p95_p05: float = 0.08
    ans_p95_p95: float = 1.00
    ans_max_p05: float = 0.30
    ans_max_p95: float = 1.80
    ans_len_p05: float = 3.20
    ans_len_p95: float = 6.18
    tau_direct: float = 0.55
    tau_esc: float = 0.38
    tau_direct_high_risk: float | None = None
    tau_esc_high_risk: float | None = None
    s1_max_tokens: int = 480
    u_post_mode: str = "blend"  # "blend" (0.35*Ud + 0.65*Ua) or "max" (Fuzzy OR)
    budget_mode: str = "v2"  # "v2" (E002), "v3" (E003), or "v4" (E004 3-tier risk)
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        queries: Sequence[str],
        draft_entropies: Sequence[float],
        correct_nothink_entropies: Sequence[float] | None = None,
        tau: float = 0.12,
        b_max: int = 8192,
        draft_tokens: int = 32,
        escalation_min_budget: int = 2048,
        meta: dict[str, Any] | None = None,
    ) -> CalibrationParams:
        """Fit 5th-95th percentiles and escalation threshold theta on calibration set."""
        raw_feats = [extract_raw_lexical_features(q) for q in queries]
        f1s = np.array([r["f1_log_len"] for r in raw_feats], dtype=np.float64)
        f2s = np.array([r["f2_math_ops"] for r in raw_feats], dtype=np.float64)
        f3s = np.array([r["f3_reasoning_cues"] for r in raw_feats], dtype=np.float64)
        f4s = np.array([r["f4_conditions"] for r in raw_feats], dtype=np.float64)
        ents = np.array(draft_entropies, dtype=np.float64)

        if correct_nothink_entropies and len(correct_nothink_entropies) >= 5:
            theta = float(
                np.percentile(np.asarray(correct_nothink_entropies, dtype=np.float64), 90)
            )
        else:
            theta = float(np.percentile(ents, 90)) if len(ents) else 0.55

        return cls(
            f1_p05=float(np.percentile(f1s, 5)),
            f1_p95=float(np.percentile(f1s, 95)),
            f2_p05=float(np.percentile(f2s, 5)),
            f2_p95=float(np.percentile(f2s, 95)),
            f3_p05=float(np.percentile(f3s, 5)),
            f3_p95=float(np.percentile(f3s, 95)),
            f4_p05=float(np.percentile(f4s, 5)),
            f4_p95=float(np.percentile(f4s, 95)),
            entropy_p05=float(np.percentile(ents, 5)) if len(ents) else 0.02,
            entropy_p95=float(np.percentile(ents, 95)) if len(ents) else 0.75,
            tau=float(tau),
            theta=theta,
            b_max=int(b_max),
            draft_tokens=int(draft_tokens),
            escalation_min_budget=int(escalation_min_budget),
            meta=meta or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def fit_v2_from_profile(
        cls,
        profile_rows: Sequence[dict[str, Any]],
        tau_direct: float = 0.55,
        tau_esc: float = 0.38,
        tau_direct_high_risk: float | None = None,
        tau_esc_high_risk: float | None = None,
        rule_set: str = "v2",
        s1_max_tokens: int = 480,
        u_post_mode: str = "blend",
        budget_mode: str = "v2",
        b_max: int = 8192,
        draft_tokens: int = 32,
        escalation_min_budget: int = 2048,
        meta: dict[str, Any] | None = None,
    ) -> CalibrationParams:
        """Fit all v2 feature & entropy 5th-95th percentiles strictly on calibration profile rows."""
        queries = [r["question"] for r in profile_rows]
        raw_feats = [extract_raw_lexical_features(q) for q in queries]
        f1s = np.array([r["f1_log_len"] for r in raw_feats], dtype=np.float64)
        f2s = np.array([r["f2_math_ops"] for r in raw_feats], dtype=np.float64)
        f3s = np.array([r["f3_reasoning_cues"] for r in raw_feats], dtype=np.float64)
        f4s = np.array([r["f4_conditions"] for r in raw_feats], dtype=np.float64)
        fls = np.array([r["f_latex"] for r in raw_feats], dtype=np.float64)

        d_means = np.array([r["draft_mean_h"] for r in profile_rows], dtype=np.float64)
        d_maxs = np.array([r["draft_max_h"] for r in profile_rows], dtype=np.float64)
        a_means = np.array([r["ans_mean_h"] for r in profile_rows], dtype=np.float64)
        a_p95s = np.array([r["ans_p95_h"] for r in profile_rows], dtype=np.float64)
        a_maxs = np.array([r["ans_max_h"] for r in profile_rows], dtype=np.float64)
        a_lens = np.array(
            [math.log1p(min(int(r["b1_tokens"]), s1_max_tokens)) for r in profile_rows],
            dtype=np.float64,
        )
        correct_ans_h = [r["ans_mean_h"] for r in profile_rows if r.get("b1_ok")]
        theta = (
            float(np.percentile(np.asarray(correct_ans_h, dtype=np.float64), 90))
            if len(correct_ans_h) >= 5
            else float(np.percentile(a_means, 90))
        )

        return cls(
            f1_p05=float(np.percentile(f1s, 5)),
            f1_p95=float(np.percentile(f1s, 95)),
            f2_p05=float(np.percentile(f2s, 5)),
            f2_p95=float(np.percentile(f2s, 95)),
            f3_p05=float(np.percentile(f3s, 5)),
            f3_p95=float(np.percentile(f3s, 95)),
            f4_p05=float(np.percentile(f4s, 5)),
            f4_p95=float(np.percentile(f4s, 95)),
            fl_p05=float(np.percentile(fls, 5)),
            fl_p95=float(np.percentile(fls, 95)),
            entropy_p05=float(np.percentile(d_means, 5)),
            entropy_p95=float(np.percentile(d_means, 95)),
            draft_max_p05=float(np.percentile(d_maxs, 5)),
            draft_max_p95=float(np.percentile(d_maxs, 95)),
            ans_mean_p05=float(np.percentile(a_means, 5)),
            ans_mean_p95=float(np.percentile(a_means, 95)),
            ans_p95_p05=float(np.percentile(a_p95s, 5)),
            ans_p95_p95=float(np.percentile(a_p95s, 95)),
            ans_max_p05=float(np.percentile(a_maxs, 5)),
            ans_max_p95=float(np.percentile(a_maxs, 95)),
            ans_len_p05=float(np.percentile(a_lens, 5)),
            ans_len_p95=float(np.percentile(a_lens, 95)),
            tau=float(tau_esc),
            theta=theta,
            b_max=int(b_max),
            draft_tokens=int(draft_tokens),
            escalation_min_budget=int(escalation_min_budget),
            feature_mode="v2",
            rule_set=str(rule_set),
            rescale_output=True,
            tau_direct=float(tau_direct),
            tau_esc=float(tau_esc),
            tau_direct_high_risk=tau_direct_high_risk,
            tau_esc_high_risk=tau_esc_high_risk,
            s1_max_tokens=int(s1_max_tokens),
            u_post_mode=str(u_post_mode),
            budget_mode=str(budget_mode),
            meta=meta or {},
        )

    @classmethod
    def load(cls, path: str | Path) -> CalibrationParams:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


class FeatureExtractor:
    """Compute normalized (C, U, R) features plus full explainability breakdown."""

    def __init__(self, calibration: CalibrationParams | None = None) -> None:
        self.calibration = calibration or CalibrationParams()

    def extract_text_features(self, query: str) -> dict[str, Any]:
        raw = extract_raw_lexical_features(query)
        cal = self.calibration
        f1_n = percentile_norm(raw["f1_log_len"], cal.f1_p05, cal.f1_p95)
        f2_n = percentile_norm(raw["f2_math_ops"], cal.f2_p05, cal.f2_p95)
        f3_n = percentile_norm(raw["f3_reasoning_cues"], cal.f3_p05, cal.f3_p95)
        f4_n = percentile_norm(raw["f4_conditions"], cal.f4_p05, cal.f4_p95)
        fl_n = percentile_norm(raw["f_latex"], cal.fl_p05, cal.fl_p95)

        if cal.feature_mode == "v2":
            w2 = cal.v2_c_weights
            c_val = float(np.clip(w2[0] * f1_n + w2[1] * f2_n + w2[2] * fl_n, 0.0, 1.0))
            r_raw, domain_label, domain_matches = classify_domain_risk_v2(query)
        else:
            w = cal.weights
            c_val = float(np.clip(w[0] * f1_n + w[1] * f2_n + w[2] * f3_n + w[3] * f4_n, 0.0, 1.0))
            r_raw, domain_label, domain_matches = classify_domain_risk(query)

        if cal.normalize_risk:
            r_val = percentile_norm(r_raw, cal.r_p05, cal.r_p95)
        else:
            r_val = float(np.clip(r_raw, 0.0, 1.0))

        return {
            "c": c_val,
            "r": r_val,
            "r_raw": r_raw,
            "domain_label": domain_label,
            "domain_matches": domain_matches,
            "raw_lexical": raw,
            "norm_lexical": {
                "f1_log_len": round(f1_n, 4),
                "f2_math_ops": round(f2_n, 4),
                "f3_reasoning_cues": round(f3_n, 4),
                "f4_conditions": round(f4_n, 4),
                "f_latex": round(fl_n, 4),
            },
        }

    def normalize_uncertainty(self, mean_entropy: float) -> float:
        cal = self.calibration
        return percentile_norm(mean_entropy, cal.entropy_p05, cal.entropy_p95)

    def compute_draft_uncertainty_v2(self, draft_stats: dict[str, float]) -> float:
        cal = self.calibration
        u_mean = percentile_norm(draft_stats["mean"], cal.entropy_p05, cal.entropy_p95)
        u_max = percentile_norm(draft_stats["max"], cal.draft_max_p05, cal.draft_max_p95)
        return float(np.clip(0.50 * u_mean + 0.50 * u_max, 0.0, 1.0))

    def compute_post_uncertainty_v2(
        self,
        u_draft: float,
        ans_stats: dict[str, float],
        s1_tokens: int,
    ) -> float:
        cal = self.calibration
        a_mean = percentile_norm(ans_stats["mean"], cal.ans_mean_p05, cal.ans_mean_p95)
        a_p95 = percentile_norm(ans_stats["p95"], cal.ans_p95_p05, cal.ans_p95_p95)
        a_max = percentile_norm(ans_stats["max"], cal.ans_max_p05, cal.ans_max_p95)
        a_len = percentile_norm(
            math.log1p(min(int(s1_tokens), cal.s1_max_tokens)),
            cal.ans_len_p05,
            cal.ans_len_p95,
        )
        u_ans = float(np.clip(0.30 * a_mean + 0.35 * a_p95 + 0.15 * a_max + 0.20 * a_len, 0.0, 1.0))
        if cal.u_post_mode == "max":
            return float(max(u_draft, u_ans))
        return float(np.clip(0.35 * u_draft + 0.65 * u_ans, 0.0, 1.0))
