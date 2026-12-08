"""Profile the 464 calibration items ONLY (no test items) to measure B1 token-level
entropy statistics and B2 accuracy/tokens for leakage-free FIS tuning.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np

from fuzzythink.benchmarks import extract_predicted_answer, grade_answer, load_benchmarks
from fuzzythink.client import FuzzyThinkEngine, build_qwen3_prompt
from fuzzythink.features import compute_token_entropy


async def main() -> None:
    out_path = Path("output/E002_cal_profile/cal_profile.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cal_items, _ = load_benchmarks(seed=42)
    print(f"[cal_profile] Loaded {len(cal_items)} calibration items ONLY.", flush=True)

    engine = FuzzyThinkEngine(
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen3-4B",
        max_answer_tokens=1536,
        timeout_s=900.0,
        seed=42,
    )
    sem = asyncio.Semaphore(64)
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)

    t0 = time.perf_counter()
    results: list[dict | None] = [None] * len(cal_items)
    done = 0

    async with httpx.AsyncClient(limits=limits) as client:

        async def _worker(idx: int, item) -> None:
            nonlocal done
            async with sem:
                # 1. Run B1 with top-20 logprobs to get full token-level entropy trajectory
                prompt_nt = build_qwen3_prompt(item.prompt, enable_thinking=False)
                b1_raw = await engine._complete(
                    client=client,
                    prompt=prompt_nt,
                    max_tokens=1536,
                    sampling=engine.nothink_sampling,
                    stop=["<|im_end|>"],
                    logprobs=20,
                    seed=42,
                )
                lps = [step for step in b1_raw["top_logprobs"] if step]
                tok_ents = [compute_token_entropy(step) for step in lps]
                draft_ents = tok_ents[:32]
                b1_text = b1_raw["text"].strip()
                b1_pred = extract_predicted_answer(b1_text, item.benchmark, choices=item.choices)
                b1_ok = grade_answer(b1_pred, item.gold, item.benchmark)

                # 2. Run B2 (full thinking budget 8192) on the same calibration item
                b2_res = await engine.run_fixed_budget(
                    client=client,
                    query=item.prompt,
                    budget=8192,
                    method_name="B2",
                    seed=42,
                )
                b2_pred = extract_predicted_answer(
                    b2_res.answer, item.benchmark, choices=item.choices
                )
                b2_ok = grade_answer(b2_pred, item.gold, item.benchmark)

                results[idx] = {
                    "item_id": item.item_id,
                    "benchmark": item.benchmark,
                    "question": item.question,
                    "gold": item.gold,
                    "b1_ok": bool(b1_ok),
                    "b1_tokens": int(b1_raw["completion_tokens"]),
                    "b1_finish": b1_raw["finish_reason"],
                    "b1_has_boxed": "\\boxed{" in b1_text,
                    "draft_mean_h": float(np.mean(draft_ents)) if draft_ents else 0.0,
                    "draft_max_h": float(np.max(draft_ents)) if draft_ents else 0.0,
                    "draft_p90_h": float(np.percentile(draft_ents, 90)) if draft_ents else 0.0,
                    "draft_std_h": float(np.std(draft_ents)) if draft_ents else 0.0,
                    "ans_mean_h": float(np.mean(tok_ents)) if tok_ents else 0.0,
                    "ans_max_h": float(np.max(tok_ents)) if tok_ents else 0.0,
                    "ans_p90_h": float(np.percentile(tok_ents, 90)) if tok_ents else 0.0,
                    "ans_p95_h": float(np.percentile(tok_ents, 95)) if tok_ents else 0.0,
                    "ans_tail_h": (
                        float(np.mean(tok_ents[len(tok_ents) // 2 :])) if tok_ents else 0.0
                    ),
                    "b2_ok": bool(b2_ok),
                    "b2_think_tokens": int(b2_res.think_tokens),
                    "b2_answer_tokens": int(b2_res.answer_tokens),
                    "b2_total_tokens": int(b2_res.total_tokens),
                }
                done += 1
                if done % 50 == 0 or done == len(cal_items):
                    print(
                        f"[cal_profile] {done}/{len(cal_items)} ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

        # Schedule math500 first for max GPU batch efficiency
        order = sorted(
            range(len(cal_items)),
            key=lambda i: (
                {"math500": 0, "gsm8k": 1, "arc_easy": 2}.get(cal_items[i].benchmark, 3),
                i,
            ),
        )
        await asyncio.gather(*(_worker(i, cal_items[i]) for i in order))

    with out_path.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    b1_acc = float(np.mean([r["b1_ok"] for r in results]))
    b2_acc = float(np.mean([r["b2_ok"] for r in results]))
    print(
        f"CAL_PROFILE_DONE n={len(results)} b1_acc={b1_acc:.4f} b2_acc={b2_acc:.4f} "
        f"elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
