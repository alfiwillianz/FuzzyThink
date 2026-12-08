# FuzzyThink

**FuzzyThink** is a transparent, sub-millisecond **System 1 Mamdani Fuzzy Inference System (FIS)** that adaptively controls Qwen3 thinking mode and continuous thinking token budgets (`B = round(y* * B_max)`), paired with a local-hostable Webchat UI with live FIS explainability.

## Architecture

1. **System 1 Probe (`k = 32` tokens, `/no_think`)**: Generates a short direct draft with `top-20` logprobs to compute mean token Shannon entropy $\bar{H}$ and normalized Draft Uncertainty $U \in [0, 1]$.
2. **Lexical & Domain Features (`< 0.1 ms`)**: Computes Query Complexity $C \in [0, 1]$ from four percentile-normalized lexical signals (`f1` log length, `f2` numbers/math ops, `f3` reasoning cues, `f4` conditional/constraint clauses) and Domain Risk $R \in [0, 1]$ (`math=1.0`, `code=0.9`, `logic/science=0.8`, `short_fact=0.3`, `conversation=0.1`).
3. **18-Rule Mamdani FIS (`< 1 ms`)**: Maps $(C, U, R) \to y^* \in [0, 1]$ via centroid defuzzification.
   - **Fast Path ($y^* < \tau = 0.12$)**: Seamlessly reuses the 32-token draft prefix in `/no_think` mode.
   - **Entropy Escalation**: If the full System 1 answer has mean entropy $\bar{H} > \theta$ (calibrated at the 90th percentile of correct `/no_think` answers), FuzzyThink escalates to System 2 with `B >= 2048`.
   - **Slow Path ($y^* \ge \tau$)**: Runs Qwen3 System 2 thinking with exact budget forcing at `B = round(y* * 8192)`.

## Quickstart — Local Webchat (RTX 5060 Ti 16 GB)

```bash
# 1. CPU-only preview (safe while GPU is busy on another project)
./scripts/serve_5060ti.sh --mock

# 2. Launch vLLM (Qwen/Qwen3-4B BF16, 12k ctx) + Webchat on http://127.0.0.1:7860
./scripts/serve_5060ti.sh --vllm

# 3. Or connect Webchat to an already-running OpenAI-compatible server on :8000
./scripts/serve_5060ti.sh --webchat-only
```

## Python One-Call API

```python
from fuzzythink import FuzzyThinkEngine

engine = FuzzyThinkEngine(base_url="http://127.0.0.1:8000/v1", model="Qwen/Qwen3-4B")
res = engine.answer("Find the remainder when 7^100 is divided by 13.")
print(res.mode, res.budget, res.y_star, res.answer)
```

## Experiments & Notebooks

See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) and the executed notebooks in `notebook/` ([`01_e001_b1_b2_b3_ft.ipynb`](notebook/01_e001_b1_b2_b3_ft.ipynb) through [`04_e004_3tier_risk_fis.ipynb`](notebook/04_e004_3tier_risk_fis.ipynb)) for the full B1 vs B2 vs B3 vs FuzzyThink comparison on ARC-Easy, GSM8K, MATH-500, and AIME 2024.
