"""FuzzyThink inference engine over OpenAI-compatible vLLM / llama.cpp backends.

Implements:
- Exact Qwen3 prompt templating for thinking and non-thinking modes
- System 1 32-token /no_think draft with top-20 logprobs entropy and seamless prefix reuse
- Mamdani FIS continuous budget allocation (B = round(y* * B_max))
- System 2 thinking with exact budget forcing (closing phrase + </think>)
- System 1 -> System 2 uncertainty escalation when full-answer mean entropy > theta
- Baselines B1 (always non-thinking), B2 (always thinking B_max), B3 (fixed budget B)
- Single-function public API: answer(query)
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from fuzzythink.features import (
    CalibrationParams,
    FeatureExtractor,
    compute_entropy_stats,
    compute_sequence_entropy,
)
from fuzzythink.fis import FISResult, MamdaniFIS

DEFAULT_SYSTEM_PROMPT = "You are a helpful, accurate, and concise assistant."
BUDGET_CLOSING_PHRASE = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"


def build_qwen3_prompt(
    query: str,
    enable_thinking: bool,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    history: list[dict[str, str]] | None = None,
) -> str:
    """Render exact Qwen3 ChatML prompt matching tokenizer.apply_chat_template."""
    parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>\n"]
    if history:
        for msg in history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{query}<|im_end|>\n")
    if enable_thinking:
        parts.append("<|im_start|>assistant\n<think>\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


@dataclass
class AnswerResult:
    query: str
    method: str
    mode: str  # "non_thinking", "thinking", "escalated_thinking"
    answer: str
    thinking: str
    draft: str
    escalated: bool
    budget_forced: bool
    c: float | None
    u: float | None
    r: float | None
    y_star: float | None
    budget: int
    draft_entropy: float | None
    answer_entropy: float | None
    draft_tokens: int
    think_tokens: int
    answer_tokens: int
    total_tokens: int
    latency_s: float
    fis: dict[str, Any] | None
    features: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FuzzyThinkEngine:
    """Async + sync controller for FuzzyThink and baselines (B1, B2, B3) on Qwen3."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "Qwen/Qwen3-4B",
        api_key: str = "EMPTY",
        calibration: CalibrationParams | None = None,
        enable_escalation: bool = True,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_answer_tokens: int = 1024,
        timeout_s: float = 900.0,
        seed: int | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.calibration = calibration or CalibrationParams()
        self.enable_escalation = enable_escalation
        self.system_prompt = system_prompt
        self.max_answer_tokens = int(max_answer_tokens)
        self.timeout_s = float(timeout_s)
        self.seed = seed

        self.extractor = FeatureExtractor(self.calibration)
        self.fis = MamdaniFIS(
            b_max=self.calibration.b_max,
            tau=self.calibration.tau,
            rule_set=self.calibration.rule_set,
            rescale_output=self.calibration.rescale_output,
        )

        # Qwen3 recommended sampling parameters (proposal Section III.H)
        self.think_sampling = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
        self.nothink_sampling = {"temperature": 0.7, "top_p": 0.80, "top_k": 20}

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def _complete(
        self,
        client: httpx.AsyncClient,
        prompt: str,
        max_tokens: int,
        sampling: dict[str, Any],
        stop: list[str] | None = None,
        logprobs: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max(1, int(max_tokens)),
            "temperature": sampling["temperature"],
            "top_p": sampling["top_p"],
            "top_k": sampling["top_k"],
            "skip_special_tokens": False,
        }
        if stop:
            payload["stop"] = stop
        if logprobs is not None:
            payload["logprobs"] = int(logprobs)
        use_seed = seed if seed is not None else self.seed
        if use_seed is not None:
            payload["seed"] = int(use_seed)

        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = await client.post(
                    f"{self.base_url}/completions",
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout_s,
                )
                resp.raise_for_status()
                break
            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_exc = exc
                if attempt == 2:
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))
        else:
            assert last_exc is not None
            raise last_exc
        data = resp.json()
        choice = data["choices"][0]
        text = choice.get("text", "")
        # Strip trailing <|im_end|> if backend included it
        if text.endswith("<|im_end|>"):
            text = text[: -len("<|im_end|>")]
        usage = data.get("usage") or {}
        comp_tokens = int(usage.get("completion_tokens", 0))

        lp_obj = choice.get("logprobs") or {}
        top_lps = lp_obj.get("top_logprobs") or []
        tokens_list = lp_obj.get("tokens") or []
        # llama.cpp llama-server returns OpenAI chat-style logprobs.content[].top_logprobs[]
        if not top_lps and isinstance(lp_obj.get("content"), list):
            parsed_lps: list[dict[str, float]] = []
            for entry in lp_obj["content"]:
                if not isinstance(entry, dict):
                    continue
                cands = entry.get("top_logprobs")
                if isinstance(cands, list) and cands:
                    parsed_lps.append(
                        {
                            str(c.get("token", idx)): float(c["logprob"])
                            for idx, c in enumerate(cands)
                            if isinstance(c, dict) and "logprob" in c
                        }
                    )
                elif "logprob" in entry:
                    parsed_lps.append({str(entry.get("token", "")): float(entry["logprob"])})
            top_lps = parsed_lps
            if comp_tokens == 0:
                comp_tokens = len(lp_obj["content"])
        if comp_tokens == 0 and tokens_list:
            comp_tokens = len(tokens_list)

        return {
            "text": text,
            "finish_reason": choice.get("finish_reason", "stop"),
            "completion_tokens": comp_tokens,
            "top_logprobs": top_lps,
        }

    async def _run_thinking_with_budget(
        self,
        client: httpx.AsyncClient,
        query: str,
        budget: int,
        history: list[dict[str, str]] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run Qwen3 System 2 with exact budget forcing (Section III.G)."""
        prompt_think = build_qwen3_prompt(
            query,
            enable_thinking=True,
            system_prompt=self.system_prompt,
            history=history,
        )
        stop_think = ["</think>", "<|im_end|>"]
        think_res = await self._complete(
            client=client,
            prompt=prompt_think,
            max_tokens=max(1, int(budget)),
            sampling=self.think_sampling,
            stop=stop_think,
            logprobs=None,
            seed=seed,
        )
        think_text = think_res["text"]
        think_tokens = think_res["completion_tokens"]
        finish_reason = think_res["finish_reason"]

        budget_forced = False
        if finish_reason == "length":
            budget_forced = True
            answer_prompt = prompt_think + think_text + BUDGET_CLOSING_PHRASE + "</think>\n\n"
        else:
            # Model finished </think> naturally before B
            answer_prompt = prompt_think + think_text + "</think>\n\n"

        ans_res = await self._complete(
            client=client,
            prompt=answer_prompt,
            max_tokens=self.max_answer_tokens,
            sampling=self.think_sampling,
            stop=["<|im_end|>"],
            logprobs=None,
            seed=seed,
        )
        return {
            "thinking": think_text.strip(),
            "answer": ans_res["text"].strip(),
            "think_tokens": think_tokens,
            "answer_tokens": ans_res["completion_tokens"],
            "budget_forced": budget_forced,
        }

    async def run_b1(
        self,
        client: httpx.AsyncClient,
        query: str,
        history: list[dict[str, str]] | None = None,
        collect_logprobs: bool = False,
        seed: int | None = None,
    ) -> AnswerResult:
        """Baseline B1: Always non-thinking."""
        t0 = time.perf_counter()
        prompt = build_qwen3_prompt(
            query,
            enable_thinking=False,
            system_prompt=self.system_prompt,
            history=history,
        )
        res = await self._complete(
            client=client,
            prompt=prompt,
            max_tokens=self.max_answer_tokens,
            sampling=self.nothink_sampling,
            stop=["<|im_end|>"],
            logprobs=20 if collect_logprobs else None,
            seed=seed,
        )
        elapsed = time.perf_counter() - t0
        ans_ent = compute_sequence_entropy(res["top_logprobs"]) if collect_logprobs else None
        draft_ent = (
            compute_sequence_entropy(res["top_logprobs"][: self.calibration.draft_tokens])
            if collect_logprobs and res["top_logprobs"]
            else None
        )
        return AnswerResult(
            query=query,
            method="B1",
            mode="non_thinking",
            answer=res["text"].strip(),
            thinking="",
            draft="",
            escalated=False,
            budget_forced=False,
            c=None,
            u=None,
            r=None,
            y_star=None,
            budget=0,
            draft_entropy=draft_ent,
            answer_entropy=ans_ent,
            draft_tokens=0,
            think_tokens=0,
            answer_tokens=res["completion_tokens"],
            total_tokens=res["completion_tokens"],
            latency_s=round(elapsed, 4),
            fis=None,
            features=None,
        )

    async def run_fixed_budget(
        self,
        client: httpx.AsyncClient,
        query: str,
        budget: int,
        method_name: str | None = None,
        history: list[dict[str, str]] | None = None,
        seed: int | None = None,
    ) -> AnswerResult:
        """Baseline B2 (B=8192) or B3 (fixed B in {512, 1024, 2048, 4096})."""
        t0 = time.perf_counter()
        label = method_name or ("B2" if budget >= self.calibration.b_max else f"B3_{budget}")
        out = await self._run_thinking_with_budget(
            client=client,
            query=query,
            budget=budget,
            history=history,
            seed=seed,
        )
        elapsed = time.perf_counter() - t0
        return AnswerResult(
            query=query,
            method=label,
            mode="thinking",
            answer=out["answer"],
            thinking=out["thinking"],
            draft="",
            escalated=False,
            budget_forced=out["budget_forced"],
            c=None,
            u=None,
            r=None,
            y_star=None,
            budget=int(budget),
            draft_entropy=None,
            answer_entropy=None,
            draft_tokens=0,
            think_tokens=out["think_tokens"],
            answer_tokens=out["answer_tokens"],
            total_tokens=out["think_tokens"] + out["answer_tokens"],
            latency_s=round(elapsed, 4),
            fis=None,
            features=None,
        )

    def _adaptive_budget_v2(self, y_norm: float, r_val: float, forced_cap: bool = False) -> int:
        """Map rescaled Mamdani output y_norm and domain risk R to a System 2 thinking budget."""
        b_max = self.calibration.b_max
        if self.calibration.budget_mode == "v4":
            if r_val >= 0.85:
                return b_max
            if forced_cap:
                return 1024
            return max(600, min(1024, int(round(y_norm * b_max))))
        if self.calibration.budget_mode == "v3":
            if r_val >= 0.85:
                if forced_cap or y_norm >= 0.60:
                    return b_max
                return max(4096, int(round(y_norm * b_max)))
            if forced_cap:
                return 1536
            return max(640, min(1536, int(round(y_norm * 2048))))

        if forced_cap and r_val >= 0.85:
            return b_max
        if r_val >= 0.85:
            if y_norm >= 0.68:
                return b_max
            return max(4096, int(round(y_norm * b_max)))
        if forced_cap:
            return max(3072, int(round(y_norm * 6144)))
        return max(self.calibration.escalation_min_budget, int(round(y_norm * 6144)))

    async def run_fuzzythink(
        self,
        client: httpx.AsyncClient,
        query: str,
        history: list[dict[str, str]] | None = None,
        include_curve: bool = False,
        seed: int | None = None,
        enable_escalation: bool | None = None,
        feature_query: str | None = None,
    ) -> AnswerResult:
        """Full FuzzyThink pipeline (v1: Figure 3; v2: E002 tuned two-stage Mamdani FIS)."""
        if self.calibration.feature_mode == "v2":
            return await self._run_fuzzythink_v2(
                client=client,
                query=query,
                history=history,
                include_curve=include_curve,
                seed=seed,
                enable_escalation=enable_escalation,
                feature_query=feature_query,
            )

        t0 = time.perf_counter()
        use_esc = self.enable_escalation if enable_escalation is None else enable_escalation

        # Step 1: Cheap lexical + domain features (C, R)
        feats = self.extractor.extract_text_features(feature_query or query)
        c_val = feats["c"]
        r_val = feats["r"]

        # Step 2: System 1 draft (/no_think, k=32 tokens + top-20 logprobs -> U)
        prompt_nothink = build_qwen3_prompt(
            query,
            enable_thinking=False,
            system_prompt=self.system_prompt,
            history=history,
        )
        draft_res = await self._complete(
            client=client,
            prompt=prompt_nothink,
            max_tokens=self.calibration.draft_tokens,
            sampling=self.nothink_sampling,
            stop=["<|im_end|>"],
            logprobs=20,
            seed=seed,
        )
        draft_text = draft_res["text"]
        draft_tokens = draft_res["completion_tokens"]
        draft_lps = draft_res["top_logprobs"]
        draft_entropy = compute_sequence_entropy(draft_lps)
        u_val = self.extractor.normalize_uncertainty(draft_entropy)

        # Step 3: Mamdani FIS inference (< 1 ms)
        fis_res: FISResult = self.fis.infer(c=c_val, u=u_val, r=r_val)
        fis_dict = fis_res.to_dict(include_curve=include_curve)

        # Step 4a: Fast path (y* < tau) -> reuse draft prefix seamlessly!
        if not fis_res.should_think:
            full_text = draft_text
            all_lps = list(draft_lps)
            cont_tokens = 0
            if draft_res["finish_reason"] == "length":
                rem_tokens = max(1, self.max_answer_tokens - draft_tokens)
                cont_res = await self._complete(
                    client=client,
                    prompt=prompt_nothink + draft_text,
                    max_tokens=rem_tokens,
                    sampling=self.nothink_sampling,
                    stop=["<|im_end|>"],
                    logprobs=20 if use_esc else None,
                    seed=seed,
                )
                full_text = draft_text + cont_res["text"]
                cont_tokens = cont_res["completion_tokens"]
                if use_esc and cont_res["top_logprobs"]:
                    all_lps.extend(cont_res["top_logprobs"])

            answer_entropy = compute_sequence_entropy(all_lps)
            s1_tokens = draft_tokens + cont_tokens

            # Step 5: Escalation check (H_bar > theta)
            if use_esc and answer_entropy > self.calibration.theta:
                esc_budget = max(fis_res.raw_budget, self.calibration.escalation_min_budget)
                s2_out = await self._run_thinking_with_budget(
                    client=client,
                    query=query,
                    budget=esc_budget,
                    history=history,
                    seed=seed,
                )
                elapsed = time.perf_counter() - t0
                return AnswerResult(
                    query=query,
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
                query=query,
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

        # Step 4b: Slow path (y* >= tau) -> System 2 thinking with budget B
        s2_out = await self._run_thinking_with_budget(
            client=client,
            query=query,
            budget=fis_res.budget,
            history=history,
            seed=seed,
        )
        elapsed = time.perf_counter() - t0
        return AnswerResult(
            query=query,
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
            # Honest accounting: draft tokens spent in System 1 + System 2 think + final answer
            total_tokens=draft_tokens + s2_out["think_tokens"] + s2_out["answer_tokens"],
            latency_s=round(elapsed, 4),
            fis=fis_dict,
            features=feats,
        )

    async def _run_fuzzythink_v2(
        self,
        client: httpx.AsyncClient,
        query: str,
        history: list[dict[str, str]] | None = None,
        include_curve: bool = False,
        seed: int | None = None,
        enable_escalation: bool | None = None,
        feature_query: str | None = None,
    ) -> AnswerResult:
        """E002 calibrated two-stage Mamdani FIS with System 1 early-exit cap & full-range budgets."""
        t0 = time.perf_counter()
        use_esc = self.enable_escalation if enable_escalation is None else enable_escalation
        cal = self.calibration

        feats = self.extractor.extract_text_features(feature_query or query)
        c_val = feats["c"]
        r_val = feats["r"]

        # Stage 1: k=32 System 1 draft (/no_think + top-20 logprobs)
        prompt_nothink = build_qwen3_prompt(
            query,
            enable_thinking=False,
            system_prompt=self.system_prompt,
            history=history,
        )
        draft_res = await self._complete(
            client=client,
            prompt=prompt_nothink,
            max_tokens=cal.draft_tokens,
            sampling=self.nothink_sampling,
            stop=["<|im_end|>"],
            logprobs=20,
            seed=seed,
        )
        draft_text = draft_res["text"]
        draft_tokens = draft_res["completion_tokens"]
        draft_lps = draft_res["top_logprobs"]
        draft_stats = compute_entropy_stats(draft_lps)
        u_draft = self.extractor.compute_draft_uncertainty_v2(draft_stats)

        fis1: FISResult = self.fis.infer(c=c_val, u=u_draft, r=r_val)
        tau_dir = (
            cal.tau_direct_high_risk
            if (r_val >= 0.85 and cal.tau_direct_high_risk is not None)
            else cal.tau_direct
        )

        # Stage 1 direct bypass for clearly hard/uncertain reasoning queries
        if fis1.y_star >= tau_dir:
            budget = self._adaptive_budget_v2(fis1.y_star, r_val, forced_cap=False)
            s2_out = await self._run_thinking_with_budget(
                client=client,
                query=query,
                budget=budget,
                history=history,
                seed=seed,
            )
            elapsed = time.perf_counter() - t0
            fis_dict = fis1.to_dict(include_curve=include_curve)
            fis_dict["stage"] = "stage1_direct"
            fis_dict["budget"] = budget
            fis_dict["should_think"] = True
            return AnswerResult(
                query=feature_query or query,
                method="FT",
                mode="thinking",
                answer=s2_out["answer"],
                thinking=s2_out["thinking"],
                draft=draft_text.strip(),
                escalated=False,
                budget_forced=s2_out["budget_forced"],
                c=round(c_val, 6),
                u=round(u_draft, 6),
                r=round(r_val, 6),
                y_star=round(fis1.y_star, 6),
                budget=budget,
                draft_entropy=round(draft_stats["mean"], 6),
                answer_entropy=None,
                draft_tokens=draft_tokens,
                think_tokens=s2_out["think_tokens"],
                answer_tokens=s2_out["answer_tokens"],
                total_tokens=draft_tokens + s2_out["think_tokens"] + s2_out["answer_tokens"],
                latency_s=round(elapsed, 4),
                fis=fis_dict,
                features=feats,
            )

        # Stage 2: Seamless prefix-reused System 1 continuation capped at s1_max_tokens
        full_text = draft_text
        all_lps = list(draft_lps)
        cont_tokens = 0
        s1_hit_cap = False
        if draft_res["finish_reason"] == "length":
            s1_cap = min(cal.s1_max_tokens, self.max_answer_tokens)
            rem_tokens = max(1, s1_cap - draft_tokens)
            cont_res = await self._complete(
                client=client,
                prompt=prompt_nothink + draft_text,
                max_tokens=rem_tokens,
                sampling=self.nothink_sampling,
                stop=["<|im_end|>"],
                logprobs=20 if use_esc else None,
                seed=seed,
            )
            full_text = draft_text + cont_res["text"]
            cont_tokens = cont_res["completion_tokens"]
            s1_hit_cap = cont_res["finish_reason"] == "length"
            if use_esc and cont_res["top_logprobs"]:
                all_lps.extend(cont_res["top_logprobs"])

        s1_tokens = draft_tokens + cont_tokens
        ans_stats = compute_entropy_stats(all_lps)
        u_post = self.extractor.compute_post_uncertainty_v2(u_draft, ans_stats, s1_tokens)
        fis2: FISResult = self.fis.infer(c=c_val, u=u_post, r=r_val)
        fis_dict = fis2.to_dict(include_curve=include_curve)

        expects_boxed = "\\boxed{" in query
        missing_boxed = expects_boxed and ("\\boxed{" not in full_text)
        tau_esc = (
            cal.tau_esc_high_risk
            if (r_val >= 0.85 and cal.tau_esc_high_risk is not None)
            else cal.tau_esc
        )
        should_escalate = use_esc and (s1_hit_cap or missing_boxed or (fis2.y_star >= tau_esc))

        if should_escalate:
            esc_budget = self._adaptive_budget_v2(
                fis2.y_star, r_val, forced_cap=(s1_hit_cap or missing_boxed)
            )
            s2_out = await self._run_thinking_with_budget(
                client=client,
                query=query,
                budget=esc_budget,
                history=history,
                seed=seed,
            )
            elapsed = time.perf_counter() - t0
            fis_dict["stage"] = (
                "stage2_s1_cap"
                if s1_hit_cap
                else ("stage2_missing_boxed" if missing_boxed else "stage2_fis_escalated")
            )
            fis_dict["budget"] = esc_budget
            fis_dict["should_think"] = True
            return AnswerResult(
                query=feature_query or query,
                method="FT",
                mode="escalated_thinking",
                answer=s2_out["answer"],
                thinking=s2_out["thinking"],
                draft=draft_text.strip(),
                escalated=True,
                budget_forced=s2_out["budget_forced"],
                c=round(c_val, 6),
                u=round(u_post, 6),
                r=round(r_val, 6),
                y_star=round(fis2.y_star, 6),
                budget=esc_budget,
                draft_entropy=round(draft_stats["mean"], 6),
                answer_entropy=round(ans_stats["mean"], 6),
                draft_tokens=s1_tokens,
                think_tokens=s2_out["think_tokens"],
                answer_tokens=s2_out["answer_tokens"],
                total_tokens=s1_tokens + s2_out["think_tokens"] + s2_out["answer_tokens"],
                latency_s=round(elapsed, 4),
                fis=fis_dict,
                features=feats,
            )

        elapsed = time.perf_counter() - t0
        fis_dict["stage"] = "stage2_system1_accepted"
        fis_dict["budget"] = 0
        fis_dict["should_think"] = False
        return AnswerResult(
            query=feature_query or query,
            method="FT",
            mode="non_thinking",
            answer=full_text.strip(),
            thinking="",
            draft=draft_text.strip(),
            escalated=False,
            budget_forced=False,
            c=round(c_val, 6),
            u=round(u_post, 6),
            r=round(r_val, 6),
            y_star=round(fis2.y_star, 6),
            budget=0,
            draft_entropy=round(draft_stats["mean"], 6),
            answer_entropy=round(ans_stats["mean"], 6),
            draft_tokens=draft_tokens,
            think_tokens=0,
            answer_tokens=s1_tokens,
            total_tokens=s1_tokens,
            latency_s=round(elapsed, 4),
            fis=fis_dict,
            features=feats,
        )

    async def answer_async(
        self,
        query: str,
        method: str = "FT",
        fixed_budget: int | None = None,
        history: list[dict[str, str]] | None = None,
        include_curve: bool = True,
        seed: int | None = None,
    ) -> AnswerResult:
        async with httpx.AsyncClient() as client:
            return await self.answer_with_client(
                client=client,
                query=query,
                method=method,
                fixed_budget=fixed_budget,
                history=history,
                include_curve=include_curve,
                seed=seed,
            )

    async def answer_with_client(
        self,
        client: httpx.AsyncClient,
        query: str,
        method: str = "FT",
        fixed_budget: int | None = None,
        history: list[dict[str, str]] | None = None,
        include_curve: bool = False,
        seed: int | None = None,
    ) -> AnswerResult:
        m = method.upper()
        if m == "B1":
            return await self.run_b1(client, query, history=history, seed=seed)
        if m == "B2":
            return await self.run_fixed_budget(
                client,
                query,
                budget=self.calibration.b_max,
                method_name="B2",
                history=history,
                seed=seed,
            )
        if m.startswith("B3"):
            if fixed_budget is None:
                parts = m.split("_")
                fixed_budget = int(parts[1]) if len(parts) > 1 else 2048
            return await self.run_fixed_budget(
                client,
                query,
                budget=fixed_budget,
                method_name=f"B3_{fixed_budget}",
                history=history,
                seed=seed,
            )
        if m == "FT":
            return await self.run_fuzzythink(
                client, query, history=history, include_curve=include_curve, seed=seed
            )
        raise ValueError(f"Unknown method: {method}")

    def answer(
        self,
        query: str,
        method: str = "FT",
        fixed_budget: int | None = None,
        history: list[dict[str, str]] | None = None,
        include_curve: bool = True,
        seed: int | None = None,
    ) -> AnswerResult:
        """Synchronous one-call API matching proposal Section VI: answer(query)."""
        return asyncio.run(
            self.answer_async(
                query=query,
                method=method,
                fixed_budget=fixed_budget,
                history=history,
                include_curve=include_curve,
                seed=seed,
            )
        )


def answer(
    query: str,
    base_url: str = "http://127.0.0.1:8000/v1",
    model: str = "Qwen/Qwen3-4B",
    calibration: CalibrationParams | None = None,
    method: str = "FT",
) -> AnswerResult:
    """Top-level convenience wrapper: fuzzythink.answer(query)."""
    engine = FuzzyThinkEngine(base_url=base_url, model=model, calibration=calibration)
    return engine.answer(query, method=method)
