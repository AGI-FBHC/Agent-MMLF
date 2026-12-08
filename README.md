# Agent-MMLF

Official core implementation of **Agent-MMLF: An Agent-Assisted Multi-Scale Multi-View Collaborative Framework for Short-Term Load Forecasting and Explanation**.

## Overview

![Overview of the Agent-MMLF Framework](assets/fig1_overview.png)

Agent-MMLF unifies pre-forecast active evidence acquisition, multi-scale multi-view probabilistic forecasting, and post-forecast counterfactual verification into a replayable closed loop centered on a **Shared Evidence Ledger**, explicitly distinguishing `OBSERVED`, `RETRIEVED`, `ESTIMATED`, and `UNKNOWN` input states.

## Architecture

<details>
<summary><b>Stage 1 — Pre-Forecast Active Inspection & Retrieval</b> (<code>src/agent/retrieval.py</code>, <code>contracts.py</code>, <code>llm_planner.py</code>)</summary>

![Pre-Forecast Active Inspection and Evidence Retrieval](assets/fig2_pre_forecast.png)

Scans all four raw views ($x_t, X_t, S_t, s$), dynamically schedules primary/backup archive lookups or causal historical estimation ($\le t_0$) within a bounded call budget (`Policy 4`), programmatically verifies site identity, release timestamps, and units, and logs `FieldMapping` entries into the Shared Evidence Ledger.

</details>

### Stage 2 — Multi-Scale Multi-View Backbone (`src/models/`)

![MMLF Forecasting Backbone](assets/fig3_mmlf_backbone.png)

- **VIM (`vim.py`)**: Aligns temporal (multi-scale causal TCN + FFT + FiLM semantic modulation), exogenous (calendar + quantile-binned weather + availability states), spatial (hybrid adaptive residual GCN), and semantic (cached BERT + MLP with behavior alignment) views into $L \times 64$ representations.
- **MVCM (`mvcm.py`)**: Extracts shared (`SRNet`) and view-specific (`DFNet`) features and fuses them via cross-view temporal attention.
- **MSLLM (`msllm.py`)**: Combines multi-scale temporal convolutions ($k = 3, 5, 7$) and a position-wise MLP with horizon-wise cross-history attention and a monotonic five-quantile head ($q_{0.05}, q_{0.10}, q_{0.50}, q_{0.90}, q_{0.95}$) calibrated via split conformal prediction ($\mathcal{L} = \mathcal{L}_{\mathrm{MSE}} + 0.2\,\mathcal{L}_{\mathrm{pin}} + 0.1\,\mathcal{L}_{\mathrm{align}}$).

<details>
<summary><b>Stage 3 — Post-Forecast Same-Slot Counterfactual Audit</b> (<code>src/agent/counterfactual.py</code>, <code>availability.py</code>)</summary>

![Post-Forecast Same-Slot Counterfactual Replay and Rule Verification](assets/fig4_post_forecast.png)

Replays same-slot counterfactual substitutions against two matched historical references on the fixed-weight model (`MMLF-Avail`) without altering the issued forecast, verifying Evidence IDs and sign consistency before releasing attributions or conservatively abstaining.

</details>

## Main Results

### 1. Point Forecasting Across 9 Benchmarks (Tables 2–5)

| Level | Dataset | MMLF RMSE ↓ | MMLF $R^2$ ↑ | Best Public Baseline (RMSE) | Same-Weather Baseline (RMSE) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| Customer | `UCI-ELD` (kW) | 12013.427 | 0.9799 | TimesNet (11221.481) | — |
| Customer | `Pecan Street`\* (kW) | **12.057** | **0.6475** | DLinear (12.423) | DLinear (12.372) |
| Customer | `Ausgrid` (kWh) | 5.200 | 0.9561 | DLinear (4.069) | — |
| Building | `BDG2`\* (kWh) | **21.552** | **0.8580** | iTransformer (31.277) | iTransformer (27.800) |
| Building | `I-BLEND` (kW) | 1055.180 | -0.0281 | iTransformer (420.735) | — |
| Building | `HEEW`\* (kWh) | 9.563 | 0.9457 | PatchTST (9.207) | PatchTST (9.151) |
| Regional | `GEFCom2012` (kW) | 2985.308 | 0.7136 | PatchTST (2476.632) | — |
| Regional | `PJM`\* (MW) | **259.819** | **0.9170** | iTransformer (281.662) | iTransformer (268.400) |
| Regional | `EIA-930`\* (MWh) | **143.272** | **0.9296** | iTransformer (173.561) | iTransformer (138.834) |

\* *US datasets paired with programmatically verified pre-origin weather observations and NWS GFS MOS forecasts (`runtime + 8h <= origin`). MMLF also achieves the lowest conformal `Winkler90` across all 9 datasets.*

### 2. Closed-Loop Agent Evaluation on BDG2 (60 Origins / 300 Cases)

| Pre-Forecast Gap Recovery (`Policy 4`) | Post-Forecast Rule Verification (`Level 4`) |
| :---: | :---: |
| ![Pre-Forecast Policy Recovery](assets/fig6_policy_recovery.png) | ![Post-Forecast Explanation Verification](assets/fig7_explanation_verification.png) |
| **100% recovery** (`120/120`), **0% false acceptance** (`0/360`); future-forecast gap RMSE `26.84 → 21.63 kWh` | **17.4%** (`522/3,000`) traceable attributions with **0/522 (0.0%) unsupported claims** |

## Repository Structure

```text
MMLF/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── assets/                        # Paper figures (Figs. 1–4, 6–7)
├── configs/                       # mmlf_config.yaml, canonical_datasets.yaml, dataset_registry.yaml
├── src/
│   ├── train.py / test.py         # Training & conformal evaluation entry points
│   ├── models/                    # VIM, MVCM, MSLLM, MMLFNet
│   ├── agent/                     # Contracts, retrieval, counterfactual, MMLF-Avail, discovery, LLM planner
│   ├── data/                      # Loaders, preprocessing, semantic encoding, benchmark adapters
│   └── utils/                     # Config, logger, losses, metrics
└── tests/                         # 53 unit tests covering architecture, losses, and closed-loop agent
```

## Installation & Quick Start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                                                           # Run 53 unit tests
python -m src.train --config configs/mmlf_config.yaml --dataset gefcom2012
python -m src.test --config configs/mmlf_config.yaml --dataset gefcom2012
export DEEPSEEK_API_KEY="your-api-key"                              # Optional: online LLM planner
```

## License

This project is released under the terms of the [LICENSE](LICENSE) file.
