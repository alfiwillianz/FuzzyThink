"""Async benchmark evaluation runner for FuzzyThink vs B1, B2, and B3 baselines.

Produces standardized experiment artifacts in output/<exp_id>/:
- config.json
- calibration.json
- predictions.jsonl
- metrics.json
- summary.csv
"""

from __future__ import annotations

import asyncio
import csv
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from fuzzythink.benchmarks import (
    BenchmarkItem,
    bootstrap_ci,
    extract_predicted_answer,
    grade_answer,
    load_benchmarks,
    mcnemar_test,
    pareto_auc,
)
from fuzzythink.client import AnswerResult, FuzzyThinkEngine
from fuzzythink.features import CalibrationParams

DEFAULT_METHODS = ["B1", "B3_512", "B3_1024", "B3_2048", "B3_4096", "B2", "FT"]
DEFAULT_BENCHMARKS = ["arc_easy", "gsm8k", "math500", "aime2024"]
MAIN_BENCHMARKS = ("arc_easy", "gsm8k", "math500")


@dataclass
class EvalConfig:
    exp_id: str = "E001_b1_b2_b3_ft"
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "Qwen/Qwen3-4B"
    api_key: str = "EMPTY"
    output_dir: str = "output/E001_b1_b2_b3_ft"
    methods: list[str] = field(default_factory=lambda: list(DEFAULT_METHODS))
    benchmarks: list[str] = field(default_factory=lambda: list(DEFAULT_BENCHMARKS))
    seed: int = 42
    cal_ratio: float = 0.20
    arc_sample_size: int = 500
    max_per_bench: int | None = None
    concurrency: int = 48
    b_max: int = 8192
    tau: float = 0.12
    draft_tokens: int = 32
    escalation_min_budget: int = 2048
    max_answer_tokens: int = 1536
    enable_escalation: bool = True
    timeout_s: float = 900.0
    resume: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _record_from_result(item: BenchmarkItem, res: AnswerResult) -> dict[str, Any]:
    pred = extract_predicted_answer(res.answer, item.benchmark, choices=item.choices)
    correct = grade_answer(pred, item.gold, item.benchmark)
    return {
        "item_id": item.item_id,
        "benchmark": item.benchmark,
        "split": item.split,
        "method": res.method,
        "mode": res.mode,
        "gold": item.gold,
        "pred": pred,
        "correct": bool(correct),
        "escalated": bool(res.escalated),
        "budget_forced": bool(res.budget_forced),
        "c": res.c,
        "u": res.u,
        "r": res.r,
        "y_star": res.y_star,
        "budget": int(res.budget),
        "draft_entropy": res.draft_entropy,
        "answer_entropy": res.answer_entropy,
        "draft_tokens": int(res.draft_tokens),
        "think_tokens": int(res.think_tokens),
        "answer_tokens": int(res.answer_tokens),
        "total_tokens": int(res.total_tokens),
        "latency_s": float(res.latency_s),
        "domain_label": (res.features or {}).get("domain_label") if res.features else None,
        "top_rule": (
            res.fis["fired_rules"][0]["description"]
            if res.fis and res.fis.get("fired_rules")
            else None
        ),
        "answer_preview": res.answer[:300],
    }


async def _run_calibration(
    cfg: EvalConfig,
    cal_items: list[BenchmarkItem],
    client: httpx.AsyncClient,
) -> tuple[CalibrationParams, list[dict[str, Any]]]:
    """Fit 5th-95th percentiles and escalation threshold theta on calibration split ONLY."""
    print(
        f"[cal] Running B1 with top-20 logprobs on {len(cal_items)} calibration items...",
        flush=True,
    )
    t0 = time.perf_counter()
    engine = FuzzyThinkEngine(
        base_url=cfg.base_url,
        model=cfg.model,
        api_key=cfg.api_key,
        calibration=CalibrationParams(
            tau=cfg.tau,
            b_max=cfg.b_max,
            draft_tokens=cfg.draft_tokens,
            escalation_min_budget=cfg.escalation_min_budget,
        ),
        max_answer_tokens=cfg.max_answer_tokens,
        timeout_s=cfg.timeout_s,
        seed=cfg.seed,
    )
    sem = asyncio.Semaphore(cfg.concurrency)
    results: list[tuple[BenchmarkItem, AnswerResult] | None] = [None] * len(cal_items)
    done = 0

    async def _worker(idx: int, item: BenchmarkItem) -> None:
        nonlocal done
        async with sem:
            res = await engine.run_b1(client, item.prompt, collect_logprobs=True, seed=cfg.seed)
            results[idx] = (item, res)
            done += 1
            if done % 100 == 0 or done == len(cal_items):
                print(
                    f"[cal] {done}/{len(cal_items)} done ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    await asyncio.gather(*(_worker(i, it) for i, it in enumerate(cal_items)))

    queries: list[str] = []
    draft_entropies: list[float] = []
    correct_nothink_entropies: list[float] = []
    wrong_nothink_entropies: list[float] = []
    cal_records: list[dict[str, Any]] = []

    for pair in results:
        assert pair is not None
        item, res = pair
        rec = _record_from_result(item, res)
        cal_records.append(rec)
        # Note: extract lexical features on raw question (without benchmark boilerplate suffix)
        queries.append(item.question)
        if res.draft_entropy is not None:
            draft_entropies.append(float(res.draft_entropy))
        if res.answer_entropy is not None:
            if rec["correct"]:
                correct_nothink_entropies.append(float(res.answer_entropy))
            else:
                wrong_nothink_entropies.append(float(res.answer_entropy))

    cal = CalibrationParams.fit(
        queries=queries,
        draft_entropies=draft_entropies,
        correct_nothink_entropies=correct_nothink_entropies,
        tau=cfg.tau,
        b_max=cfg.b_max,
        draft_tokens=cfg.draft_tokens,
        escalation_min_budget=cfg.escalation_min_budget,
        meta={
            "exp_id": cfg.exp_id,
            "n_cal": len(cal_items),
            "cal_b1_acc": round(float(np.mean([r["correct"] for r in cal_records])), 4),
            "n_correct_nothink": len(correct_nothink_entropies),
            "n_wrong_nothink": len(wrong_nothink_entropies),
            "mean_correct_entropy": (
                round(float(np.mean(correct_nothink_entropies)), 4)
                if correct_nothink_entropies
                else None
            ),
            "mean_wrong_entropy": (
                round(float(np.mean(wrong_nothink_entropies)), 4)
                if wrong_nothink_entropies
                else None
            ),
            "cal_elapsed_s": round(time.perf_counter() - t0, 2),
        },
    )
    print(
        f"[cal] Fitted calibration in {time.perf_counter() - t0:.1f}s: "
        f"cal_B1_acc={cal.meta['cal_b1_acc']:.3f}, "
        f"ent_p05={cal.entropy_p05:.4f}, ent_p95={cal.entropy_p95:.4f}, theta={cal.theta:.4f}",
        flush=True,
    )
    return cal, cal_records


async def _run_method_on_items(
    cfg: EvalConfig,
    engine: FuzzyThinkEngine,
    client: httpx.AsyncClient,
    method: str,
    items: list[BenchmarkItem],
    done_keys: set[tuple[str, str]],
    pred_path: Path,
) -> list[dict[str, Any]]:
    pending = [it for it in items if (method, it.item_id) not in done_keys]
    if not pending:
        print(f"[{method}] All {len(items)} items already completed (resume).", flush=True)
        return []

    # Schedule longest-running benchmarks first so batch utilization stays high (no AIME tail stragglers)
    bench_order = {"aime2024": 0, "math500": 1, "gsm8k": 2, "arc_easy": 3}
    pending.sort(key=lambda it: (bench_order.get(it.benchmark, 4), it.item_id))

    print(
        f"[{method}] Running {len(pending)}/{len(items)} test items (concurrency={cfg.concurrency})...",
        flush=True,
    )
    t0 = time.perf_counter()
    sem = asyncio.Semaphore(cfg.concurrency)
    write_lock = asyncio.Lock()
    new_records: list[dict[str, Any]] = []
    completed = 0

    async def _worker(item: BenchmarkItem) -> None:
        nonlocal completed
        async with sem:
            # For FuzzyThink, extract lexical/domain features on clean question text while prompting with formatted prompt
            if method == "FT":
                res = await engine.run_fuzzythink(
                    client=client,
                    query=item.prompt,
                    include_curve=False,
                    seed=cfg.seed,
                    feature_query=item.question,
                )
            else:
                res = await engine.answer_with_client(
                    client=client,
                    query=item.prompt,
                    method=method,
                    include_curve=False,
                    seed=cfg.seed,
                )
            rec = _record_from_result(item, res)
            async with write_lock:
                with pred_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                new_records.append(rec)
                completed += 1
                if completed % 100 == 0 or completed == len(pending):
                    acc_so_far = float(np.mean([r["correct"] for r in new_records]))
                    tok_so_far = float(np.mean([r["total_tokens"] for r in new_records]))
                    print(
                        f"[{method}] {completed}/{len(pending)} "
                        f"acc={acc_so_far:.3f} mean_tok={tok_so_far:.0f} "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

    await asyncio.gather(*(_worker(it) for it in pending))
    return new_records


async def _run_ft_item(
    engine: FuzzyThinkEngine,
    client: httpx.AsyncClient,
    item: BenchmarkItem,
    seed: int | None = None,
) -> AnswerResult:
    """Run FuzzyThink using raw question for lexical/domain features and formatted prompt for LLM."""
    from fuzzythink.client import build_qwen3_prompt
    from fuzzythink.features import compute_sequence_entropy

    t0 = time.perf_counter()
    feats = engine.extractor.extract_text_features(item.question)
    c_val = feats["c"]
    r_val = feats["r"]

    prompt_nothink = build_qwen3_prompt(
        item.prompt,
        enable_thinking=False,
        system_prompt=engine.system_prompt,
    )
    draft_res = await engine._complete(
        client=client,
        prompt=prompt_nothink,
        max_tokens=engine.calibration.draft_tokens,
        sampling=engine.nothink_sampling,
        stop=["<|im_end|>"],
        logprobs=20,
        seed=seed,
    )
    draft_text = draft_res["text"]
    draft_tokens = draft_res["completion_tokens"]
    draft_lps = draft_res["top_logprobs"]
    draft_entropy = compute_sequence_entropy(draft_lps)
    u_val = engine.extractor.normalize_uncertainty(draft_entropy)

    fis_res = engine.fis.infer(c=c_val, u=u_val, r=r_val)
    fis_dict = fis_res.to_dict(include_curve=False)

    if not fis_res.should_think:
        full_text = draft_text
        all_lps = list(draft_lps)
        cont_tokens = 0
        if draft_res["finish_reason"] == "length":
            rem_tokens = max(1, engine.max_answer_tokens - draft_tokens)
            cont_res = await engine._complete(
                client=client,
                prompt=prompt_nothink + draft_text,
                max_tokens=rem_tokens,
                sampling=engine.nothink_sampling,
                stop=["<|im_end|>"],
                logprobs=20 if engine.enable_escalation else None,
                seed=seed,
            )
            full_text = draft_text + cont_res["text"]
            cont_tokens = cont_res["completion_tokens"]
            if engine.enable_escalation and cont_res["top_logprobs"]:
                all_lps.extend(cont_res["top_logprobs"])

        answer_entropy = compute_sequence_entropy(all_lps)
        s1_tokens = draft_tokens + cont_tokens

        if engine.enable_escalation and answer_entropy > engine.calibration.theta:
            esc_budget = max(fis_res.raw_budget, engine.calibration.escalation_min_budget)
            s2_out = await engine._run_thinking_with_budget(
                client=client,
                query=item.prompt,
                budget=esc_budget,
                seed=seed,
            )
            elapsed = time.perf_counter() - t0
            return AnswerResult(
                query=item.question,
                method="FT",
                mode="escalated_thinking",
                answer=s2_out["answer"],
                thinking=s2_out["thinking"],
                draft=draft_text.strip(),
                escalated=True,
                budget_forced=s2_out["budget_forced"],
                c=round(c_val, 6),
                u=round(u_val, 6),
                r=round(r_val, 6),
                y_star=round(fis_res.y_star, 6),
                budget=esc_budget,
                draft_entropy=round(draft_entropy, 6),
                answer_entropy=round(answer_entropy, 6),
                draft_tokens=s1_tokens,
                think_tokens=s2_out["think_tokens"],
                answer_tokens=s2_out["answer_tokens"],
                total_tokens=s1_tokens + s2_out["think_tokens"] + s2_out["answer_tokens"],
                latency_s=round(elapsed, 4),
                fis=fis_dict,
                features=feats,
            )

        elapsed = time.perf_counter() - t0
        return AnswerResult(
            query=item.question,
            method="FT",
            mode="non_thinking",
            answer=full_text.strip(),
            thinking="",
            draft=draft_text.strip(),
            escalated=False,
            budget_forced=False,
            c=round(c_val, 6),
            u=round(u_val, 6),
            r=round(r_val, 6),
            y_star=round(fis_res.y_star, 6),
            budget=0,
            draft_entropy=round(draft_entropy, 6),
            answer_entropy=round(answer_entropy, 6),
            draft_tokens=draft_tokens,
            think_tokens=0,
            answer_tokens=s1_tokens,
            total_tokens=s1_tokens,
            latency_s=round(elapsed, 4),
            fis=fis_dict,
            features=feats,
        )

    s2_out = await engine._run_thinking_with_budget(
        client=client,
        query=item.prompt,
        budget=fis_res.budget,
        seed=seed,
    )
    elapsed = time.perf_counter() - t0
    return AnswerResult(
        query=item.question,
        method="FT",
        mode="thinking",
        answer=s2_out["answer"],
        thinking=s2_out["thinking"],
        draft=draft_text.strip(),
        escalated=False,
        budget_forced=s2_out["budget_forced"],
        c=round(c_val, 6),
        u=round(u_val, 6),
        r=round(r_val, 6),
        y_star=round(fis_res.y_star, 6),
        budget=fis_res.budget,
        draft_entropy=round(draft_entropy, 6),
        answer_entropy=None,
        draft_tokens=draft_tokens,
        think_tokens=s2_out["think_tokens"],
        answer_tokens=s2_out["answer_tokens"],
        total_tokens=draft_tokens + s2_out["think_tokens"] + s2_out["answer_tokens"],
        latency_s=round(elapsed, 4),
        fis=fis_dict,
        features=feats,
    )


def summarize_predictions(
    records: list[dict[str, Any]],
    methods: list[str],
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute metrics.json and summary.csv rows from test predictions."""
    by_method_bench: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    benchmarks_present: list[str] = []
    for r in records:
        if r.get("split") != "test":
            continue
        m = r["method"]
        b = r["benchmark"]
        by_method_bench[(m, b)].append(r)
        if b not in benchmarks_present:
            benchmarks_present.append(b)

    def _agg_stats(
        rows: list[dict[str, Any]], b2_mean_tokens: float | None = None
    ) -> dict[str, Any]:
        if not rows:
            return {}
        correct = [1.0 if r["correct"] else 0.0 for r in rows]
        tot_tok = [float(r["total_tokens"]) for r in rows]
        think_tok = [float(r["think_tokens"]) for r in rows]
        draft_tok = [float(r["draft_tokens"]) for r in rows]
        ans_tok = [float(r["answer_tokens"]) for r in rows]
        lat = [float(r["latency_s"]) for r in rows]
        pct_think = float(np.mean([1.0 if r["mode"] != "non_thinking" else 0.0 for r in rows]))
        pct_esc = float(np.mean([1.0 if r["escalated"] else 0.0 for r in rows]))
        pct_forced = float(np.mean([1.0 if r["budget_forced"] else 0.0 for r in rows]))

        acc_ci = bootstrap_ci(correct, n_boot=1000, seed=seed)
        tok_ci = bootstrap_ci(tot_tok, n_boot=1000, seed=seed)
        mean_tok = float(np.mean(tot_tok))
        tok_savings = (
            round(100.0 * (1.0 - mean_tok / b2_mean_tokens), 2)
            if b2_mean_tokens and b2_mean_tokens > 0
            else None
        )
        return {
            "n": len(rows),
            "accuracy": round(float(np.mean(correct)), 4),
            "acc_ci_low": acc_ci["ci_low"],
            "acc_ci_high": acc_ci["ci_high"],
            "mean_tokens": round(mean_tok, 2),
            "tokens_ci_low": tok_ci["ci_low"],
            "tokens_ci_high": tok_ci["ci_high"],
            "median_tokens": round(float(np.median(tot_tok)), 2),
            "mean_draft_tokens": round(float(np.mean(draft_tok)), 2),
            "mean_think_tokens": round(float(np.mean(think_tok)), 2),
            "mean_answer_tokens": round(float(np.mean(ans_tok)), 2),
            "token_savings_vs_b2_pct": tok_savings,
            "latency_p50_s": round(float(np.percentile(lat, 50)), 3),
            "latency_p95_s": round(float(np.percentile(lat, 95)), 3),
            "pct_thinking": round(100.0 * pct_think, 2),
            "pct_escalated": round(100.0 * pct_esc, 2),
            "pct_budget_forced": round(100.0 * pct_forced, 2),
        }

    # Build slices: each benchmark + "overall_main" (arc_easy + gsm8k + math500) + "overall_all"
    slice_defs: list[tuple[str, list[str]]] = [(b, [b]) for b in benchmarks_present]
    main_present = [b for b in MAIN_BENCHMARKS if b in benchmarks_present]
    if len(main_present) >= 2:
        slice_defs.append(("overall_main", main_present))
    if len(benchmarks_present) >= 2 and set(benchmarks_present) != set(main_present):
        slice_defs.append(("overall_all", benchmarks_present))

    metrics: dict[str, Any] = {
        "by_slice": {},
        "pareto_auc": {},
        "mcnemar_ft_vs_baselines": {},
    }
    csv_rows: list[dict[str, Any]] = []

    for slice_name, benches in slice_defs:
        slice_map: dict[str, list[dict[str, Any]]] = {}
        for m in methods:
            rows = []
            for b in benches:
                rows.extend(by_method_bench.get((m, b), []))
            if rows:
                slice_map[m] = rows

        b2_tok = (
            float(np.mean([r["total_tokens"] for r in slice_map["B2"]]))
            if "B2" in slice_map and slice_map["B2"]
            else None
        )

        metrics["by_slice"][slice_name] = {}
        for m in methods:
            if m not in slice_map:
                continue
            st = _agg_stats(slice_map[m], b2_mean_tokens=b2_tok)
            metrics["by_slice"][slice_name][m] = st
            csv_rows.append({"slice": slice_name, "method": m, **st})

        # Pareto AUC: baseline frontier (B1, B3_*, B2) vs frontier including FT
        baseline_pts = [
            (
                metrics["by_slice"][slice_name][m]["mean_tokens"],
                metrics["by_slice"][slice_name][m]["accuracy"],
            )
            for m in methods
            if m != "FT" and m in metrics["by_slice"][slice_name]
        ]
        all_pts = [
            (
                metrics["by_slice"][slice_name][m]["mean_tokens"],
                metrics["by_slice"][slice_name][m]["accuracy"],
            )
            for m in methods
            if m in metrics["by_slice"][slice_name]
        ]
        max_tok = max((p[0] for p in all_pts), default=1.0)
        metrics["pareto_auc"][slice_name] = {
            "baselines_only": pareto_auc(baseline_pts, max_tokens=max_tok),
            "with_ft": pareto_auc(all_pts, max_tokens=max_tok),
            "max_tokens_scale": round(max_tok, 2),
        }

        # Paired McNemar's tests: FT vs each baseline
        if "FT" in slice_map:
            ft_by_id = {r["item_id"]: bool(r["correct"]) for r in slice_map["FT"]}
            mc_map: dict[str, Any] = {}
            for m in methods:
                if m == "FT" or m not in slice_map:
                    continue
                base_by_id = {r["item_id"]: bool(r["correct"]) for r in slice_map[m]}
                common_ids = sorted(set(ft_by_id.keys()) & set(base_by_id.keys()))
                if common_ids:
                    a_vec = [base_by_id[i] for i in common_ids]
                    b_vec = [ft_by_id[i] for i in common_ids]
                    mc_map[f"FT_vs_{m}"] = mcnemar_test(a_vec, b_vec)
            metrics["mcnemar_ft_vs_baselines"][slice_name] = mc_map

    return metrics, csv_rows


async def run_evaluation_async(cfg: EvalConfig) -> dict[str, Any]:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    t_start = time.perf_counter()
    print(
        f"[eval] Loading benchmarks: {cfg.benchmarks} (seed={cfg.seed}, max_per_bench={cfg.max_per_bench})",
        flush=True,
    )
    cal_items, test_items = load_benchmarks(
        seed=cfg.seed,
        cal_ratio=cfg.cal_ratio,
        arc_sample_size=cfg.arc_sample_size,
        benchmarks=cfg.benchmarks,
        max_per_bench=cfg.max_per_bench,
    )
    print(f"[eval] Loaded {len(cal_items)} cal items, {len(test_items)} test items.", flush=True)

    cal_path = out_dir / "calibration.json"
    pred_path = out_dir / "predictions.jsonl"

    limits = httpx.Limits(
        max_connections=max(cfg.concurrency * 2, 64),
        max_keepalive_connections=max(cfg.concurrency, 32),
    )
    async with httpx.AsyncClient(limits=limits) as client:
        # Step 1: Calibration (cal split only)
        if cfg.resume and cal_path.exists():
            cal = CalibrationParams.load(cal_path)
            print(f"[cal] Loaded existing calibration from {cal_path}", flush=True)
        else:
            cal, cal_records = await _run_calibration(cfg, cal_items, client)
            cal.save(cal_path)
            with (out_dir / "calibration_predictions.jsonl").open("w", encoding="utf-8") as fh:
                for rec in cal_records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Step 2: Load existing test predictions if resuming
        done_keys: set[tuple[str, str]] = set()
        if cfg.resume and pred_path.exists():
            for line in pred_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    done_keys.add((r["method"], r["item_id"]))
            print(f"[eval] Resuming with {len(done_keys)} existing predictions.", flush=True)
        elif pred_path.exists():
            pred_path.unlink()

        engine = FuzzyThinkEngine(
            base_url=cfg.base_url,
            model=cfg.model,
            api_key=cfg.api_key,
            calibration=cal,
            enable_escalation=cfg.enable_escalation,
            max_answer_tokens=cfg.max_answer_tokens,
            timeout_s=cfg.timeout_s,
            seed=cfg.seed,
        )

        for method in cfg.methods:
            await _run_method_on_items(
                cfg=cfg,
                engine=engine,
                client=client,
                method=method,
                items=test_items,
                done_keys=done_keys,
                pred_path=pred_path,
            )

    # Step 3: Aggregate metrics from all predictions on disk
    all_records = [
        json.loads(line)
        for line in pred_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    metrics, csv_rows = summarize_predictions(all_records, methods=cfg.methods, seed=cfg.seed)
    metrics["exp_id"] = cfg.exp_id
    metrics["runtime_s"] = round(time.perf_counter() - t_start, 2)
    metrics["n_cal"] = len(cal_items)
    metrics["n_test"] = len(test_items)
    metrics["calibration"] = cal.to_dict()

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if csv_rows:
        fieldnames = list(csv_rows[0].keys())
        with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    print(
        f"EVAL_DONE exp_id={cfg.exp_id} runtime_s={metrics['runtime_s']} "
        f"n_records={len(all_records)}",
        flush=True,
    )
    return metrics


def run_evaluation(cfg: EvalConfig) -> dict[str, Any]:
    return asyncio.run(run_evaluation_async(cfg))
