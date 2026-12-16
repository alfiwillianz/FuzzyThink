"""Local-hostable FastAPI Webchat for FuzzyThink with live Mamdani FIS explainability.

Supports any OpenAI-compatible backend (vLLM, llama.cpp llama-server, SGLang)
and includes a CPU-only mock mode for UI testing when the local GPU is busy.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fuzzythink.client import AnswerResult, FuzzyThinkEngine
from fuzzythink.features import CalibrationParams, FeatureExtractor
from fuzzythink.fis import MamdaniFIS

STATIC_DIR = Path(__file__).resolve().parent / "static"
REPO_ROOT = Path(__file__).resolve().parent.parent
APP_VERSION = "0.1.0"
DISCONNECT_POLL_S = 0.5


def _find_default_calibration() -> CalibrationParams:
    """Load the latest calibrated parameters from output/ if available, else defaults."""
    env_cal = os.environ.get("FUZZYTHINK_CALIBRATION")
    if env_cal and Path(env_cal).exists():
        return CalibrationParams.load(env_cal)
    out_root = REPO_ROOT / "output"
    if out_root.exists():
        candidates = sorted(out_root.glob("E*/calibration.json"), reverse=True)
        for cand in candidates:
            if "debug" not in cand.parent.name:
                return CalibrationParams.load(cand)
        if candidates:
            return CalibrationParams.load(candidates[0])
    return CalibrationParams()


class AppState:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "Qwen/Qwen3-4B",
        api_key: str = "EMPTY",
        mock_mode: bool = False,
        calibration: CalibrationParams | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.mock_mode = mock_mode
        self.calibration = calibration or _find_default_calibration()
        self.enable_escalation = True
        self.rebuild_engine()

    def rebuild_engine(self) -> None:
        self.engine = FuzzyThinkEngine(
            base_url=self.base_url,
            model=self.model,
            api_key=self.api_key,
            calibration=self.calibration,
            enable_escalation=self.enable_escalation,
        )


STATE = AppState(
    base_url=os.environ.get("FUZZYTHINK_BASE_URL", "http://127.0.0.1:8000/v1"),
    model=os.environ.get("FUZZYTHINK_MODEL", "Qwen/Qwen3-4B"),
    api_key=os.environ.get("FUZZYTHINK_API_KEY", "EMPTY"),
    mock_mode=os.environ.get("FUZZYTHINK_MOCK", "0") == "1",
)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    method: str = Field(default="FT")
    fixed_budget: int | None = None
    compare_methods: list[str] | None = None
    history: list[dict[str, str]] | None = None
    use_mock: bool | None = None


class FISPreviewRequest(BaseModel):
    c: float = Field(..., ge=0.0, le=1.0)
    u: float = Field(..., ge=0.0, le=1.0)
    r: float = Field(..., ge=0.0, le=1.0)
    tau: float | None = Field(default=None, ge=0.0, le=1.0)
    b_max: int | None = Field(default=None, ge=64, le=32768)


class ConfigUpdateRequest(BaseModel):
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None
    mock_mode: bool | None = None
    tau: float | None = Field(default=None, ge=0.0, le=1.0)
    theta: float | None = Field(default=None, ge=0.0, le=5.0)
    b_max: int | None = Field(default=None, ge=256, le=32768)
    enable_escalation: bool | None = None


def _mock_answer(query: str, method: str, fixed_budget: int | None = None) -> AnswerResult:
    """Deterministic CPU-only mock response for testing UI & FIS explainability without a GPU."""
    t0 = time.perf_counter()
    extractor = FeatureExtractor(STATE.calibration)
    feats = extractor.extract_text_features(query)
    c_val = feats["c"]
    r_val = feats["r"]
    # Simulate plausible draft entropy correlated with complexity and risk
    sim_entropy = round(0.06 + 0.35 * c_val + 0.25 * r_val, 4)
    u_val = extractor.normalize_uncertainty(sim_entropy)
    fis_res = STATE.engine.fis.infer(c=c_val, u=u_val, r=r_val)
    fis_dict = fis_res.to_dict(include_curve=True)

    m = method.upper()
    if m == "B1":
        return AnswerResult(
            query=query,
            method="B1",
            mode="non_thinking",
            answer=f"[Mock B1 /no_think] Quick direct reply to: {query[:120]}",
            thinking="",
            draft="",
            escalated=False,
            budget_forced=False,
            c=None,
            u=None,
            r=None,
            y_star=None,
            budget=0,
            draft_entropy=None,
            answer_entropy=None,
            draft_tokens=0,
            think_tokens=0,
            answer_tokens=42,
            total_tokens=42,
            latency_s=round(time.perf_counter() - t0 + 0.18, 4),
            fis=None,
            features=None,
        )
    if m == "B2" or m.startswith("B3"):
        if m == "B2":
            b = STATE.calibration.b_max
        elif fixed_budget:
            b = fixed_budget
        elif "_" in m:
            b = int(m.split("_")[1])
        else:
            b = 2048
        used = min(b, int(350 + 2200 * (0.4 * c_val + 0.6 * r_val)))
        return AnswerResult(
            query=query,
            method=m if m == "B2" else f"B3_{b}",
            mode="thinking",
            answer=f"[Mock {m}] Detailed reasoned answer (budget={b}) for: {query[:120]}",
            thinking=f"Mock System 2 chain-of-thought allocated up to {b} tokens; used {used} tokens.",
            draft="",
            escalated=False,
            budget_forced=used >= b,
            c=None,
            u=None,
            r=None,
            y_star=None,
            budget=b,
            draft_entropy=None,
            answer_entropy=None,
            draft_tokens=0,
            think_tokens=used,
            answer_tokens=96,
            total_tokens=used + 96,
            latency_s=round(time.perf_counter() - t0 + used / 1200.0, 4),
            fis=None,
            features=None,
        )

    # Mock FT
    if not fis_res.should_think:
        return AnswerResult(
            query=query,
            method="FT",
            mode="non_thinking",
            answer=f"[Mock FuzzyThink System 1] Direct answer (reused 32-token draft; y*={fis_res.y_star:.3f} < tau={fis_res.tau}): {query[:120]}",
            thinking="",
            draft=f"[Mock 32-tok draft] {query[:60]}...",
            escalated=False,
            budget_forced=False,
            c=round(c_val, 6),
            u=round(u_val, 6),
            r=round(r_val, 6),
            y_star=round(fis_res.y_star, 6),
            budget=0,
            draft_entropy=sim_entropy,
            answer_entropy=sim_entropy,
            draft_tokens=32,
            think_tokens=0,
            answer_tokens=54,
            total_tokens=54,
            latency_s=round(time.perf_counter() - t0 + 0.22, 4),
            fis=fis_dict,
            features=feats,
        )
    used_think = min(fis_res.budget, int(fis_res.budget * 0.72))
    return AnswerResult(
        query=query,
        method="FT",
        mode="thinking",
        answer=f"[Mock FuzzyThink System 2] Reasoned answer with adaptive budget B={fis_res.budget} (y*={fis_res.y_star:.3f}) for: {query[:120]}",
        thinking=f"Mock System 2 reasoning triggered by Mamdani FIS (C={c_val:.2f}, U={u_val:.2f}, R={r_val:.2f} -> B={fis_res.budget} tokens).",
        draft=f"[Mock 32-tok draft] Initial System 1 probe (H={sim_entropy:.3f})...",
        escalated=False,
        budget_forced=False,
        c=round(c_val, 6),
        u=round(u_val, 6),
        r=round(r_val, 6),
        y_star=round(fis_res.y_star, 6),
        budget=fis_res.budget,
        draft_entropy=sim_entropy,
        answer_entropy=None,
        draft_tokens=32,
        think_tokens=used_think,
        answer_tokens=110,
        total_tokens=32 + used_think + 110,
        latency_s=round(time.perf_counter() - t0 + used_think / 1200.0, 4),
        fis=fis_dict,
        features=feats,
    )


def create_app() -> FastAPI:
    app = FastAPI(title="FuzzyThink Local Webchat", version=APP_VERSION)
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        backend_ok = False
        backend_models: list[str] = []
        backend_error: str | None = None
        if not STATE.mock_mode:
            try:
                async with httpx.AsyncClient(timeout=4.0) as client:
                    resp = await client.get(
                        f"{STATE.base_url}/models",
                        headers={"Authorization": f"Bearer {STATE.api_key}"},
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        backend_models = [m.get("id", "") for m in data.get("data", [])]
                        backend_ok = True
                    else:
                        backend_error = f"HTTP {resp.status_code}"
            except Exception as exc:
                backend_error = str(exc)
        return {
            "status": "ok",
            "version": APP_VERSION,
            "mock_mode": STATE.mock_mode,
            "backend_ok": backend_ok,
            "backend_url": STATE.base_url,
            "configured_model": STATE.model,
            "backend_models": backend_models,
            "backend_error": backend_error,
        }

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return {
            "base_url": STATE.base_url,
            "model": STATE.model,
            "mock_mode": STATE.mock_mode,
            "enable_escalation": STATE.enable_escalation,
            "calibration": STATE.calibration.to_dict(),
            "output_mfs": STATE.engine.fis.output_mf_curves(curve_points=101),
        }

    @app.post("/api/config")
    async def update_config(req: ConfigUpdateRequest) -> dict[str, Any]:
        if req.base_url is not None:
            STATE.base_url = req.base_url.rstrip("/")
        if req.model is not None:
            STATE.model = req.model
        if req.api_key is not None:
            STATE.api_key = req.api_key
        if req.mock_mode is not None:
            STATE.mock_mode = req.mock_mode
        if req.tau is not None:
            STATE.calibration.tau = req.tau
        if req.theta is not None:
            STATE.calibration.theta = req.theta
        if req.b_max is not None:
            STATE.calibration.b_max = req.b_max
        if req.enable_escalation is not None:
            STATE.enable_escalation = req.enable_escalation
        STATE.rebuild_engine()
        return await get_config()

    @app.post("/api/fis/preview")
    async def fis_preview(req: FISPreviewRequest) -> dict[str, Any]:
        fis = MamdaniFIS(
            b_max=req.b_max or STATE.calibration.b_max,
            tau=req.tau if req.tau is not None else STATE.calibration.tau,
            rule_set=STATE.calibration.rule_set,
            rescale_output=STATE.calibration.rescale_output,
        )
        res = fis.infer(c=req.c, u=req.u, r=req.r)
        return {
            "fis": res.to_dict(include_curve=True, curve_points=101),
            "output_mfs": fis.output_mf_curves(curve_points=101),
        }

    @app.post("/api/chat")
    async def chat(req: ChatRequest, request: Request) -> dict[str, Any]:
        use_mock = STATE.mock_mode if req.use_mock is None else req.use_mock
        methods = req.compare_methods if req.compare_methods else [req.method]

        if use_mock:
            results = [
                _mock_answer(req.query, method=m, fixed_budget=req.fixed_budget).to_dict()
                for m in methods
            ]
            return {"results": results, "mock": True}

        async def run_methods() -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            async with httpx.AsyncClient() as client:
                for m in methods:
                    res = await STATE.engine.answer_with_client(
                        client=client,
                        query=req.query,
                        method=m,
                        fixed_budget=req.fixed_budget,
                        history=req.history,
                        include_curve=True,
                    )
                    out.append(res.to_dict())
            return out

        # Kalau browser menekan "Hentikan" (koneksi putus), batalkan task supaya koneksi
        # ke backend LLM ikut ditutup dan GPU tidak terus memproses jawaban yang dibuang.
        task = asyncio.create_task(run_methods())
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=DISCONNECT_POLL_S)
                if done:
                    break
                if await request.is_disconnected():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                    raise HTTPException(status_code=499, detail="Client disconnected")
            results = task.result()
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"LLM backend error ({STATE.base_url}): {exc}",
            ) from exc
        finally:
            if not task.done():
                task.cancel()
        return {"results": results, "mock": False}

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FuzzyThink Local Webchat")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--base-url", default=STATE.base_url)
    parser.add_argument("--model", default=STATE.model)
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--mock", action="store_true", help="Run in CPU-only mock mode without GPU")
    args = parser.parse_args()

    STATE.base_url = args.base_url.rstrip("/")
    STATE.model = args.model
    STATE.mock_mode = args.mock
    if args.calibration:
        STATE.calibration = CalibrationParams.load(args.calibration)
    STATE.rebuild_engine()

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
