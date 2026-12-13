# FuzzyThink Experiment Log

Every experiment changes one main idea relative to its parent. All heavy GPU evaluations run on **Qwen/Qwen3-4B** (BF16, vLLM with prefix caching) on an RTX PRO 6000 96 GB GPU with strict 20% calibration (`n=464`) / 80% test (`n=1,855`) splits (AIME 2024: `n=30`, 100% test, reported separately). Zero test labels are touched during calibration or rule tuning.

## Summary Table

| Exp ID | Parent | Main Idea | Main Acc (B1 / B2 / FT) | All-4 Acc (B2 / FT) | AIME 2024 (B2 / FT) | Main Tokens (B2 / FT) | Savings vs B2 | Latency p50/p95 FT (s) | % Thinking FT | McNemar p (Main FT vs B2 / B3_2048) | Runtime |
| --- | --- | --- | --- | --- | --- | --- | ---: | --- | ---: | --- | ---: |
| `E001_b1_b2_b3_ft` | — | Zero-shot Table 2 MFs (18-rule Mamdani FIS, $k=32$ draft reuse, $\tau=0.12$, $\theta=0.1372$) | `0.8830` / `0.9369` / `0.9305` | `0.9310` / `0.9210` | `0.5667` / `0.3333` | `1565.9` / `1300.9` | `16.92%` | `16.91 / 114.94` | `82.64%` (`1.46%` esc) | `0.1189` / `0.0032` | `2264.6s` |
| `E002_tuned_fis` | `E001_b1_b2_b3_ft` | Calibration-tuned complexity `(f1, f2, f_latex)`, 6-tier risk, `TUNED_RULES` + rescaled output `[0, 1]`, 480-tok S1 cap, post-S1 blend escalation (`0.55/0.38`) | `0.8830` / `0.9369` / `0.9191` | `0.9310` / `0.9135` | `0.5667` / `0.5667` | `1565.9` / `1010.7` | `35.45%` | `5.11 / 177.97` | `27.49%` (`11.32%` esc) | `0.0005` / `0.8965` | `1054.5s` |
| `E003_fuzzy_or_budget` | `E002_tuned_fis` | Fuzzy-OR uncertainty `max(U_draft, U_ans)`, calibrated thresholds (`0.40/0.18`), risk-aware crisp budget scaling (`640–1536` for $R<0.85$, `4096–8192` for $R\ge 0.85$) | `0.8830` / `0.9369` / `0.9272` | `0.9310` / `0.9210` | `0.5667` / `0.5333` | `1565.9` / `1144.0` | `26.94%` | `7.92 / 155.62` | `48.63%` (`23.72%` esc) | `0.0445` / `0.0725` | `1078.0s` |
| **`E004_3tier_risk_fis`** | `E003_fuzzy_or_budget` | **27-rule strictly monotonic 3-tier-Risk Mamdani FIS (`Rendah` fact/science, `Sedang` word-math direct crisp `600–1024`, `Tinggi` symbolic-math/code `8192`)** | **`0.8830` / `0.9369` / `0.9305`** | **`0.9310` / `0.9252`** | **`0.5667` / `0.6000`** | **`1565.9` / `1145.0`** | **`26.88%`** | **`12.44 / 167.93`** | **`56.28%` (`14.18%` esc)** | **`0.1818` / `0.0152`** | `1103.5s` |

## Winner (`E004_3tier_risk_fis`) Per-Benchmark Comparison (`Qwen/Qwen3-4B`, `seed=42`)

| Benchmark | n | B1 Acc / Tok | B3_512 Acc / Tok | B3_1024 Acc / Tok | B3_2048 Acc / Tok | B3_4096 Acc / Tok | B2 Acc / Tok | **E004 FT Acc / Tok** | **FT Savings vs B2** | FT %Think (%Esc) | McNemar p (FT vs B2) |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `arc_easy` | 400 | `0.9550` / 48.3 | `0.9750` / 539.2 | `0.9750` / 585.8 | `0.9700` / 606.6 | `0.9700` / 635.4 | `0.9700` / 611.7 | **`0.9675` / 155.7** | **74.55%** | 17.3% (4.5%) | `1.0000` |
| `gsm8k` | 1055 | `0.9071` / 203.0 | `0.9384` / 620.0 | `0.9393` / 847.6 | `0.9403` / 1011.5 | `0.9431` / 1122.4 | `0.9422` / 1156.9 | **`0.9384` / 717.8** | **37.96%** | 62.0% (11.2%) | `0.6177` |
| `math500` | 400 | `0.7475` / 579.8 | `0.7950` / 1069.9 | `0.7975` / 1550.8 | `0.8075` / 2174.1 | `0.8575` / 2920.3 | `0.8900` / 3598.8 | **`0.8725` / 3261.0** | **9.39%** | 80.3% (31.8%) | `0.2100` |
| **`overall_main`** | **1855** | `0.8830` / 250.9 | `0.9154` / 699.6 | `0.9164` / 942.8 | `0.9181` / 1174.9 | `0.9305` / 1405.0 | `0.9369` / 1565.9 | **`0.9305` / 1145.0** | **26.88%** | 56.3% (14.2%) | **`0.1818`** |
| `aime2024` *(sep)* | 30 | `0.1667` / 1434.1 | `0.1667` / 1776.1 | `0.1667` / 2323.5 | `0.2667` / 3236.0 | `0.4333` / 5101.8 | `0.5667` / 7904.8 | **`0.6000` / 8069.4** | `-2.08%` *(faster p50)* | 100.0% (10.0%) | **`1.0000`** |
| **`overall_all`** | **1885** | `0.8716` / 269.7 | `0.9034` / 716.7 | `0.9045` / 964.8 | `0.9077` / 1207.7 | `0.9225` / 1463.9 | `0.9310` / 1666.8 | **`0.9252` / 1255.2** | **24.69%** | 57.0% (14.1%) | **`0.2416`** |

### Why `E004` Wins

1. **Zero significant accuracy loss vs `B2` on EVERY benchmark** (`arc_easy` $p=1.00$, `gsm8k` $p=0.62$, `math500` $p=0.21$, `aime2024` $p=1.00$ with `+3.33 pp` above `B2`, `overall_main` $p=0.18$, `overall_all` $p=0.24$).
2. **Strictly dominates `B3_2048` and `B3_4096`**: Beats `B3_2048` by `+1.24 pp` on `overall_main` ($p=0.0152$) and `+1.75 pp` on `overall_all` ($p=0.0008$) with **fewer tokens** (`1,145` vs `1,175`), and matches/beats `B3_4096` (`93.05%` main, `92.52%` vs `92.25%` all-4) with **260 fewer tokens** on `overall_main` (`209` fewer on `overall_all`).
3. **Massive speed & token wins on easy/medium workloads**: `74.6%` token savings + `11.1×` faster median latency on `arc_easy`, `38.0%` token savings + `45.6%` lower p95 latency on `gsm8k`, and `+26.7 pp` jump on `aime2024` over `E001` ($p=0.0215$).

---

## `E005_baselines_b4_b5_b6` — Remaining Baselines (B4, B5, B6)

Evaluated on `Qwen/Qwen3-4B` (`seed=42`, `n=1,855` `overall_main` + `n=30` `aime2024`). B5 Logistic + Linear Regression fitted strictly on the 464 calibration items (`output/E005_baselines_b4_b5_b6/b5_cal.json`).

| Method | ARC-Easy | GSM8K | MATH-500 | `overall_main` Acc / Tok | Savings vs B2 | % Think | McNemar p (vs B2 / vs E004) | AIME 2024 |
| --- | --- | --- | --- | --- | ---: | ---: | --- | --- |
| **B4** (Crisp `C>0.5 \| U>0.5`) | `0.9650` / 292.7 | `0.9261` / 765.6 | `0.8700` / 3194.1 | `0.9224` / 1187.3 | `24.18%` | `50.8%` | `<1e-4` / `0.1329` | `0.5667` / 7936.8 |
| **B5** (LogReg + LinReg on `C,U,R`) | `0.9625` / 68.2 | `0.9308` / 615.8 | `0.8200` / 2171.4 | `0.9137` / 833.1 | `46.79%` | `47.6%` | `<1e-4` / `0.0010` | `0.2667` / 3737.8 |
| **B6** (Self-Decide, no closing phrase) | `0.9700` / 611.7 | `0.9412` / 1155.9 | `0.8425` / 3510.1 | `0.9261` / 1546.2 | `1.26%` | `100.0%` | `<1e-4` / `0.4282` | `0.4333` / 7292.0 |
| **FT (`E004` Mamdani 27-rule)** | `0.9675` / 155.7 | `0.9384` / 717.8 | `0.8725` / 3261.0 | **`0.9305` / 1145.0** | **`26.88%`** | `56.3%` | **`0.1818`** / — | **`0.6000` / 8069.4** |

---

## `E006_ablations` — Full Ablation Study (i–v) & Calibration-Only GA Tuning

All ablations relative to `E004_3tier_risk_fis` on `Qwen/Qwen3-4B` (`n=1,855` `overall_main` + `n=30` `aime2024`). GA tuning (`output/E006_ablations/ga_cal.json`) optimized strictly on the 464 calibration items (`cal_acc=0.9504 @ 766.0 tok`).

| Ablation | ARC-Easy | GSM8K | MATH-500 | `overall_main` Acc / Tok | Savings vs B2 | % Think (% Esc) | McNemar p (vs B2 / vs E004) | AIME 2024 |
| --- | --- | --- | --- | --- | ---: | ---: | --- | --- |
| `(i) Abl_no_C` (`C=0.5`) | `0.9750` / 167.8 | `0.9412` / 841.2 | `0.8800` / 3201.4 | `0.9353` / 1204.9 | `23.05%` | `69.7%` (`9.4%`) | `0.7552` / `0.2892` | `0.5333` / 7728.6 |
| `(i) Abl_no_U` (no draft) | `0.9575` / 70.2 | `0.9412` / 762.9 | `0.8875` / 3142.7 | `0.9332` / 1126.7 | `28.05%` | `65.0%` (`0.0%`) | `0.4011` / `0.5966` | `0.5333` / 7426.0 |
| `(i) Abl_no_R` (`R=0.5`) | `0.9725` / 133.1 | `0.9100` / 333.5 | `0.7650` / 1363.0 | `0.8922` / 512.3 | `67.29%` | `28.1%` (`5.9%`) | `<1e-6` / `<1e-6` | `0.0667` / 2279.8 |
| `(ii) Abl_gauss` (Gaussian MFs) | `0.9725` / 149.3 | `0.9412` / 936.4 | `0.8800` / 3320.4 | `0.9348` / 1280.8 | `18.21%` | `71.7%` (`7.4%`) | `0.5847` / `0.3581` | `0.5000` / 7500.7 |
| `(iii) Abl_sugeno0` (Zero-order Sugeno) | `0.9725` / 143.7 | `0.9374` / 704.1 | **`0.8975` / 3285.5** | **`0.9364` / 1139.9** | **`27.20%`** | `52.9%` (`13.8%`) | **`1.0000`** / `0.1848` | `0.5333` / 7857.5 |
| `(iv) Abl_no_esc` (escalation OFF) | `0.9625` / 119.1 | `0.9327` / 634.2 | `0.7425` / 2202.4 | `0.8981` / 861.3 | `45.00%` | `42.1%` (`0.0%`) | `<1e-6` / `<1e-6` | `0.4000` / 6846.4 |
| `(v) Abl_ga` (GA-tuned MFs & $\tau$) | `0.9625` / 125.5 | `0.9175` / 439.5 | `0.8900` / 3028.3 | `0.9213` / 930.0 | `40.61%` | `32.3%` (`8.2%`) | `0.0006` / `0.0784` | `0.5667` / 7581.9 |
