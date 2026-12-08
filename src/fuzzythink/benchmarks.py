"""Benchmark loaders, deterministic calibration/test splits, answer graders, and statistical tests.

Implements Section IV.B and IV.D of proposal.pdf:
- ARC-Easy (500 sampled from 2,376 test): 20% cal / 80% test
- GSM8K (1,319 test): 20% cal / 80% test
- MATH-500 (500 test): 20% cal / 80% test
- AIME 2024 (30): 100% test, reported separately
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest


@dataclass(frozen=True)
class BenchmarkItem:
    item_id: str
    benchmark: str  # "arc_easy", "gsm8k", "math500", "aime2024"
    split: str  # "cal" or "test"
    question: str
    prompt: str
    gold: str
    choices: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_arc_prompt(
    question: str, labels: Sequence[str], texts: Sequence[str]
) -> tuple[str, dict[str, str]]:
    # Normalize numeric labels (1,2,3,4) to letters (A,B,C,D) for consistent prompting/grading
    norm_labels: list[str] = []
    letter_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    choices: dict[str, str] = {}
    lines = [question.strip(), "", "Choices:"]
    for lbl, txt in zip(labels, texts):
        nl = letter_map.get(str(lbl).strip(), str(lbl).strip().upper())
        norm_labels.append(nl)
        choices[nl] = str(txt).strip()
        lines.append(f"{nl}. {txt.strip()}")
    lines.append("")
    lines.append("Respond with the correct option letter inside \\boxed{...}, e.g., \\boxed{A}.")
    return "\n".join(lines), choices


def format_math_prompt(question: str, benchmark: str) -> str:
    if benchmark == "aime2024":
        suffix = "Solve the problem and put your final integer answer (between 0 and 999) inside \\boxed{...}."
    elif benchmark == "gsm8k":
        suffix = "Solve the problem and put your final numerical answer inside \\boxed{...}."
    else:
        suffix = "Solve the problem and put your final answer inside \\boxed{...}."
    return f"{question.strip()}\n\n{suffix}"


def _extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_text)
    if m:
        return m.group(1).strip().replace(",", "")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", answer_text)
    return nums[-1].replace(",", "") if nums else answer_text.strip()


def load_benchmarks(
    seed: int = 42,
    cal_ratio: float = 0.20,
    arc_sample_size: int = 500,
    benchmarks: Sequence[str] = ("arc_easy", "gsm8k", "math500", "aime2024"),
    max_per_bench: int | None = None,
) -> tuple[list[BenchmarkItem], list[BenchmarkItem]]:
    """Load the 4 benchmarks and return (calibration_items, test_items) without leakage."""
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    cal_items: list[BenchmarkItem] = []
    test_items: list[BenchmarkItem] = []

    def _split_and_append(items: list[BenchmarkItem], allow_cal: bool) -> None:
        if max_per_bench is not None and len(items) > max_per_bench:
            idx = np.sort(rng.choice(len(items), size=max_per_bench, replace=False))
            items = [items[i] for i in idx]
        if not allow_cal:
            test_items.extend(items)
            return
        n = len(items)
        perm = rng.permutation(n)
        n_cal = max(1, int(round(n * cal_ratio))) if n >= 2 else 0
        cal_idx = set(perm[:n_cal].tolist())
        for i, it in enumerate(items):
            if i in cal_idx:
                cal_items.append(
                    BenchmarkItem(
                        item_id=it.item_id,
                        benchmark=it.benchmark,
                        split="cal",
                        question=it.question,
                        prompt=it.prompt,
                        gold=it.gold,
                        choices=it.choices,
                    )
                )
            else:
                test_items.append(it)

    if "arc_easy" in benchmarks:
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        n_total = len(ds)
        sample_n = min(arc_sample_size, n_total)
        sample_idx = np.sort(rng.choice(n_total, size=sample_n, replace=False))
        letter_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
        arc_list: list[BenchmarkItem] = []
        for idx in sample_idx.tolist():
            row = ds[idx]
            prompt, choices = format_arc_prompt(
                row["question"],
                row["choices"]["label"],
                row["choices"]["text"],
            )
            gold = letter_map.get(
                str(row["answerKey"]).strip(), str(row["answerKey"]).strip().upper()
            )
            arc_list.append(
                BenchmarkItem(
                    item_id=f"arc_easy_{row['id']}",
                    benchmark="arc_easy",
                    split="test",
                    question=row["question"],
                    prompt=prompt,
                    gold=gold,
                    choices=choices,
                )
            )
        _split_and_append(arc_list, allow_cal=True)

    if "gsm8k" in benchmarks:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        gsm_list: list[BenchmarkItem] = []
        for idx, row in enumerate(ds):
            gold = _extract_gsm8k_gold(row["answer"])
            gsm_list.append(
                BenchmarkItem(
                    item_id=f"gsm8k_{idx:04d}",
                    benchmark="gsm8k",
                    split="test",
                    question=row["question"],
                    prompt=format_math_prompt(row["question"], "gsm8k"),
                    gold=gold,
                )
            )
        _split_and_append(gsm_list, allow_cal=True)

    if "math500" in benchmarks:
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        math_list: list[BenchmarkItem] = []
        for idx, row in enumerate(ds):
            uid = row.get("unique_id", f"math500_{idx:04d}")
            math_list.append(
                BenchmarkItem(
                    item_id=f"math500_{idx:04d}_{uid}",
                    benchmark="math500",
                    split="test",
                    question=row["problem"],
                    prompt=format_math_prompt(row["problem"], "math500"),
                    gold=str(row["answer"]).strip(),
                )
            )
        _split_and_append(math_list, allow_cal=True)

    if "aime2024" in benchmarks:
        try:
            ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
        except Exception:
            ds = load_dataset("Maxwell-Jia/AIME_2024", split="train")
        aime_list: list[BenchmarkItem] = []
        for idx, row in enumerate(ds):
            prob = row.get("problem") or row.get("Problem")
            ans = str(row.get("answer") or row.get("Answer")).strip()
            pid = row.get("id") or row.get("ID") or f"{idx:02d}"
            aime_list.append(
                BenchmarkItem(
                    item_id=f"aime2024_{pid}",
                    benchmark="aime2024",
                    split="test",
                    question=str(prob),
                    prompt=format_math_prompt(str(prob), "aime2024"),
                    gold=ans,
                )
            )
        _split_and_append(aime_list, allow_cal=False)

    return cal_items, test_items


def extract_last_boxed(text: str) -> str | None:
    """Extract content of the last \\boxed{...} balancing nested braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        idx = text.rfind("\\fbox{")
        if idx < 0:
            return None
        start = idx + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


def _strip_think_tags(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip()


def _normalize_latex_answer(ans: str) -> str:
    s = ans.strip()
    # Strip surrounding $ or \( \)
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"^\\\(|\\\)$", "", s).strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "%").replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "")
    # Remove \text{...} wrapper if whole string
    s = re.sub(r"^\\text\{(.+)\}$", r"\1", s)
    s = re.sub(r"^\\mathrm\{(.+)\}$", r"\1", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.rstrip(".")
    # Compact whitespace
    s = re.sub(r"\s+", "", s)
    # Remove thousands commas inside numbers like 1,200
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return s


def _try_parse_number(s: str) -> Fraction | float | None:
    t = _normalize_latex_answer(s)
    if not t:
        return None
    # Handle trailing %
    is_pct = False
    if t.endswith("%"):
        is_pct = True
        t = t[:-1]
    # Handle \frac{a}{b}
    m_frac = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", t)
    if m_frac:
        sign = -1 if m_frac.group(1) == "-" else 1
        num = int(m_frac.group(2)) * sign
        den = int(m_frac.group(3))
        if den != 0:
            val = Fraction(num, den)
            return val / 100 if is_pct else val
    # Handle simple a/b
    m_slash = re.fullmatch(r"(-?\d+)/(-?\d+)", t)
    if m_slash:
        den = int(m_slash.group(2))
        if den != 0:
            val = Fraction(int(m_slash.group(1)), den)
            return val / 100 if is_pct else val
    # Plain int or float
    if re.fullmatch(r"-?\d+(?:\.\d+)?", t):
        try:
            val = Fraction(t)
            return val / 100 if is_pct else val
        except ValueError:
            try:
                fval = float(t)
                return fval / 100.0 if is_pct else fval
            except ValueError:
                return None
    return None


def extract_predicted_answer(
    response_text: str, benchmark: str, choices: dict[str, str] | None = None
) -> str:
    clean = _strip_think_tags(response_text)
    boxed = extract_last_boxed(clean)

    if benchmark == "arc_easy":
        if boxed:
            b = _normalize_latex_answer(boxed).upper()
            m = re.search(r"\b([A-E])\b", b)
            if m:
                return m.group(1)
            if len(b) == 1 and b in "ABCDE":
                return b
            # If boxed contains choice text
            if choices:
                for letter, ctext in choices.items():
                    if _normalize_latex_answer(ctext).lower() == b.lower():
                        return letter
        # Try explicit answer pattern
        m = re.search(
            r"(?:final\s+answer|correct\s+answer|the\s+answer\s+is|answer)\s*(?:is|:)?\s*\*{0,2}\(?([A-E])\)?\*{0,2}\b",
            clean,
            re.IGNORECASE,
        )
        if m:
            return m.group(1).upper()
        # Last standalone capital letter A-E in last 2 lines
        tail = "\n".join(clean.splitlines()[-3:])
        ms = re.findall(r"\b([A-E])\b", tail)
        if ms:
            return ms[-1].upper()
        return boxed.strip() if boxed else ""

    if boxed is not None:
        return boxed.strip()

    if benchmark in ("gsm8k", "aime2024"):
        m_hash = re.search(r"####\s*([^\n]+)", clean)
        if m_hash:
            return m_hash.group(1).strip()
        m_ans = re.search(
            r"(?:final\s+answer|the\s+answer\s+is|answer)\s*(?:is|:|=)?\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)",
            clean,
            re.IGNORECASE,
        )
        if m_ans:
            return m_ans.group(1).strip()
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", clean)
        if nums:
            return nums[-1].strip()
        return ""

    # MATH-500 fallback when no \boxed
    m_ans = re.search(
        r"(?:final\s+answer|the\s+answer\s+is|answer)\s*(?:is|:)\s*([^\n.]+)", clean, re.IGNORECASE
    )
    if m_ans:
        return m_ans.group(1).strip()
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def grade_answer(pred_raw: str, gold_raw: str, benchmark: str) -> bool:
    """Exact-match grader supporting ARC-Easy letters, GSM8K/AIME numbers, and MATH-500 LaTeX."""
    if not pred_raw:
        return False

    if benchmark == "arc_easy":
        return pred_raw.strip().upper()[:1] == gold_raw.strip().upper()[:1]

    if benchmark == "aime2024":
        p_num = _try_parse_number(pred_raw)
        g_num = _try_parse_number(gold_raw)
        if p_num is not None and g_num is not None:
            return abs(float(p_num) - float(g_num)) < 1e-6
        return pred_raw.strip().lstrip("0") == gold_raw.strip().lstrip("0")

    p_norm = _normalize_latex_answer(pred_raw)
    g_norm = _normalize_latex_answer(gold_raw)
    if p_norm.lower() == g_norm.lower():
        return True

    p_num = _try_parse_number(pred_raw)
    g_num = _try_parse_number(gold_raw)
    if p_num is not None and g_num is not None:
        if isinstance(p_num, Fraction) and isinstance(g_num, Fraction):
            return p_num == g_num
        return math.isclose(float(p_num), float(g_num), rel_tol=1e-5, abs_tol=1e-6)

    # Optional sympy equivalence check for MATH-500 algebraic expressions
    if benchmark == "math500":
        try:
            import sympy as sp
            from sympy.parsing.latex import parse_latex

            expr_p = parse_latex(pred_raw)
            expr_g = parse_latex(gold_raw)
            diff = sp.simplify(expr_p - expr_g)
            if diff == 0:
                return True
        except Exception:
            pass

    return False


def mcnemar_test(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, Any]:
    """Paired exact McNemar's test comparing two methods on the same test items."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if len(a) != len(b):
        raise ValueError("Mismatched lengths for McNemar test")
    n01 = int(np.sum((~a) & b))  # A wrong, B right
    n10 = int(np.sum(a & (~b)))  # A right, B wrong
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(n01, n10), n_disc, 0.5, alternative="two-sided").pvalue)
    return {
        "n": int(len(a)),
        "acc_a": round(float(np.mean(a)), 6),
        "acc_b": round(float(np.mean(b)), 6),
        "diff_b_minus_a": round(float(np.mean(b) - np.mean(a)), 6),
        "n10_a_only": n10,
        "n01_b_only": n01,
        "p_value": round(p_val, 6),
    }


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    stat_fn: Any = np.mean,
) -> dict[str, float]:
    """Bootstrap 95% CI (default 1000 resamples per Section IV.D)."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    stats = np.asarray([float(stat_fn(arr[row])) for row in idx], dtype=np.float64)
    lo = float(np.percentile(stats, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(stats, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "estimate": round(float(stat_fn(arr)), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
    }


def pareto_auc(points: Sequence[tuple[float, float]], max_tokens: float | None = None) -> float:
    """Compute normalized Area Under the Pareto Frontier of (mean_tokens, accuracy)."""
    if not points:
        return 0.0
    pts = sorted([(float(t), float(a)) for t, a in points], key=lambda p: p[0])
    scale = float(max_tokens) if max_tokens else max(p[0] for p in pts)
    if scale <= 0.0:
        return 0.0

    # Upper Pareto envelope: non-decreasing accuracy as tokens increase
    frontier_x = [0.0]
    frontier_y = [0.0]
    best_acc = 0.0
    for tok, acc in pts:
        x = min(tok / scale, 1.0)
        if acc >= best_acc:
            best_acc = acc
            frontier_x.append(x)
            frontier_y.append(best_acc)
    if frontier_x[-1] < 1.0:
        frontier_x.append(1.0)
        frontier_y.append(best_acc)

    return round(float(np.trapezoid(frontier_y, frontier_x)), 6)
