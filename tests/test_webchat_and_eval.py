"""Unit tests for the FastAPI webchat (CPU-only mock mode) and evaluation summary logic."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fuzzythink.eval_runner import summarize_predictions  # noqa: E402
from webchat.app import STATE, create_app  # noqa: E402


def test_webchat_endpoints_mock_mode() -> None:
    STATE.mock_mode = True
    STATE.rebuild_engine()
    client = TestClient(create_app())

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "<title>FuzzyThink" in r_root.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["mock_mode"] is True
    assert r_health.json()["version"] == create_app().version

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg_data = r_cfg.json()
    assert "output_mfs" in cfg_data
    assert "calibration" in cfg_data

    r_prev = client.post("/api/fis/preview", json={"c": 0.85, "u": 0.90, "r": 1.0})
    assert r_prev.status_code == 200
    fis = r_prev.json()["fis"]
    assert fis["should_think"] is True
    assert fis["budget"] > 6000
    assert len(fis["curve"]["y"]) == 101

    r_chat = client.post(
        "/api/chat",
        json={
            "query": "What is the capital of France?",
            "method": "FT",
            "use_mock": True,
        },
    )
    assert r_chat.status_code == 200
    results = r_chat.json()["results"]
    assert len(results) == 1
    assert results[0]["method"] == "FT"
    assert results[0]["fis"] is not None

    r_cmp = client.post(
        "/api/chat",
        json={
            "query": "Find the sum of all integers n <= 100 such that n^2 + 1 is divisible by 5.",
            "compare_methods": ["B1", "FT", "B2"],
            "use_mock": True,
        },
    )
    assert r_cmp.status_code == 200
    cmp_res = r_cmp.json()["results"]
    assert [x["method"] for x in cmp_res] == ["B1", "FT", "B2"]
    assert cmp_res[1]["fis"]["should_think"] is True


def test_mock_b3_budget_resolution() -> None:
    STATE.mock_mode = True
    STATE.rebuild_engine()
    client = TestClient(create_app())

    def budget(payload: dict) -> int:
        resp = client.post("/api/chat", json={"query": "2+2?", "use_mock": True, **payload})
        assert resp.status_code == 200
        return resp.json()["results"][0]["budget"]

    assert budget({"method": "B3_1024"}) == 1024
    assert budget({"method": "B3", "fixed_budget": 777}) == 777
    assert budget({"method": "B3"}) == 2048
    assert budget({"method": "B2"}) == STATE.calibration.b_max


def test_chat_cancels_backend_work_when_client_disconnects(monkeypatch) -> None:
    import asyncio

    from fastapi import Request

    from webchat import app as webchat_app

    cancelled = asyncio.Event()

    async def slow_answer(**_kwargs):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def always_disconnected(_self) -> bool:
        return True

    STATE.mock_mode = False
    STATE.rebuild_engine()
    monkeypatch.setattr(STATE.engine, "answer_with_client", slow_answer)
    monkeypatch.setattr(Request, "is_disconnected", always_disconnected)
    monkeypatch.setattr(webchat_app, "DISCONNECT_POLL_S", 0.01)
    try:
        client = TestClient(create_app())
        resp = client.post("/api/chat", json={"query": "hard question", "method": "B2"})
        assert resp.status_code == 499
        assert cancelled.is_set()
    finally:
        STATE.mock_mode = True
        STATE.rebuild_engine()


def test_summarize_predictions_metrics() -> None:
    records = []
    for i in range(10):
        records.append(
            {
                "item_id": f"arc_{i}",
                "benchmark": "arc_easy",
                "split": "test",
                "method": "B1",
                "mode": "non_thinking",
                "correct": i < 8,
                "escalated": False,
                "budget_forced": False,
                "draft_tokens": 0,
                "think_tokens": 0,
                "answer_tokens": 40,
                "total_tokens": 40,
                "latency_s": 0.3,
            }
        )
        records.append(
            {
                "item_id": f"arc_{i}",
                "benchmark": "arc_easy",
                "split": "test",
                "method": "B2",
                "mode": "thinking",
                "correct": i < 9,
                "escalated": False,
                "budget_forced": False,
                "draft_tokens": 0,
                "think_tokens": 600,
                "answer_tokens": 40,
                "total_tokens": 640,
                "latency_s": 2.4,
            }
        )
        records.append(
            {
                "item_id": f"arc_{i}",
                "benchmark": "arc_easy",
                "split": "test",
                "method": "FT",
                "mode": "non_thinking" if i < 7 else "thinking",
                "correct": i < 9,
                "escalated": i == 7,
                "budget_forced": False,
                "draft_tokens": 32,
                "think_tokens": 0 if i < 7 else 300,
                "answer_tokens": 40,
                "total_tokens": 40 if i < 7 else 372,
                "latency_s": 0.4 if i < 7 else 1.5,
            }
        )

    metrics, csv_rows = summarize_predictions(records, methods=["B1", "B2", "FT"])
    assert len(csv_rows) == 3
    ft_st = metrics["by_slice"]["arc_easy"]["FT"]
    assert ft_st["accuracy"] == 0.9
    assert ft_st["pct_thinking"] == 30.0
    assert ft_st["pct_escalated"] == 10.0
    assert ft_st["token_savings_vs_b2_pct"] > 70.0
    assert "FT_vs_B2" in metrics["mcnemar_ft_vs_baselines"]["arc_easy"]
