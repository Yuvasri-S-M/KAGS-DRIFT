# KAGS-DRIFT

### Real-Time Behavioural Drift Detection for Banking Account Takeover

<img width="490" height="241" alt="KAGS-DRIFT overview" src="https://github.com/user-attachments/assets/5907643f-3daf-4c91-befb-fdddde9b0c37" />

<p align="center">A machine learning research prototype for identifying suspicious behavioural changes in banking sessions and detecting potential account takeover activity.</p>

> **Note:** All evaluation uses synthetic benchmarks and public datasets. No real bank data has been used, so the results do not show how the system would perform in production.

---

## 1. Overview

Account takeover (ATO) fraud rarely looks like one strange event. A patient attacker changes a customer's behaviour a little at a time, stays below alarm thresholds and cashes out later.

**KAGS-DRIFT** (Kinematic Account-Behavioural Gradient-Scoring Drift) watches the trajectory of each customer's behaviour instead of scoring sessions in isolation.

### Key Highlights

- Personal behavioural baseline for every customer.
- Kalman-filtered drift velocity and acceleration.
- Separation of settling life events and travel from ongoing takeovers.
- Gradient-boosting classifier, with an optional five-model ensemble.
- Plain-language reason codes and alert tiers for analysts.
- REST API and interactive replay dashboard.

## 2. How It Works

1. **Observe:** a strictly causal per-customer state machine turns events into behaviour channels. Training and live scoring use the same code.
2. **Measure:** it computes distance from the customer's baseline, velocity, acceleration, drift energy, settling and reversion ratios, and baseline creep.
3. **Decide:** a model scores 21 engineered features. The score is smoothed over 3 sessions and compared with a threshold calibrated on genuine validation customers (5% false-alarm budget).
4. **Explain:** each alert gets reason codes, a tier and a recommended action.

The baseline is built during a warm-up of 30 days or at least 10 sessions.

## 3. System Architecture

<img width="477" height="142" alt="KAGS-DRIFT architecture" src="https://github.com/user-attachments/assets/46ea75f1-517a-45a5-9b8b-235ba0e277db" />

*Figure: Overall architecture of the KAGS-DRIFT system.*

## 4. Detection Scenarios

| Scenario | Description |
|---|---|
| Retail | Behavioural changes in simulated retail banking sessions. |
| Mule | New-account monitoring for mule-like behaviour. |
| Maker-Checker / Pair | Drift in approver pairs, such as rubber-stamping or credential sharing. |

## 6. Dashboard and Replay Analysis

<img width="490" height="353" alt="Replay dashboard" src="https://github.com/user-attachments/assets/5e4e04a0-6791-4d26-b26c-669a4ae521df" />

The replay streams a simulated 150-customer bank in time order. The dashboard shows case files, alert reasons, attack types, model metrics and architecture.

## 7. Model Evaluation

<img width="601" height="301" alt="Feature configuration comparison" src="https://github.com/user-attachments/assets/9c80411d-ef04-4261-be81-ca51b066998c" />

### Saved retail model (seed 7, 122 simulated test clients)

| Metric | Value |
|---|---|
| ROC-AUC (session level) | 0.924 |
| PR-AUC (session level) | 0.708 |
| Accuracy (client level) | 0.787 |
| Precision (client level) | 0.737 |
| Recall before cash-out | 0.636 |
| F1 score | 0.683 |
| False-alarm rate | 12.8% (target 5%) |

| Takeover type | Detected before cash-out |
|---|---|
| Adaptive | 16 / 16 |
| Slow | 11 / 16 |
| Abrupt | 1 / 12 |

### Dashboard replay (seed 21, 150 customers)

- 62.5% of takeovers (35 of 56) stopped before cash-out.
- Median warning of 12.8 days.
- False-alarm rate of 7.4% (7 of 94 genuine customers).

### ROC-AUC across domains

| Domain | CERT-trained, adapted | EWMA baseline | Own-data model |
|---|---|---|---|
| Retail | 0.762 | 0.739 | 0.863 |
| Mule | 0.713 | 0.612 | 0.816 |
| Pair | 0.834 | 0.736 | 0.851 |

## 8. Behavioural Feature Analysis

### Feature Importance

<img width="481" height="279" alt="Feature importance" src="https://github.com/user-attachments/assets/953cc0ce-e803-4b7b-bfeb-7aad301c52e3" />

The strongest features in the saved model are the precursor ratio, the largest channel z-score and drift energy. Precursor signals are simulated, so their importance may not carry over to real data.

### Behavioural Drift Analysis

<img width="482" height="408" alt="Behavioural drift over time" src="https://github.com/user-attachments/assets/b5d264c0-24b2-4328-92a2-9942596d1043" />

## 9. Trained Model Artifacts

| File | Description |
|---|---|
| `models/gbm.joblib` | Saved HistGradientBoosting model |
| `models/gbm_ensemble.joblib` | Saved weighted ensemble (HistGradientBoosting, Random Forest, Gradient Boosting, Logistic Regression, Decision Tree) |

<img width="287" height="196" alt="Saved model files" src="https://github.com/user-attachments/assets/7b385f93-6e98-4848-907c-43c9636af8ad" />

## 10. API

The FastAPI service requires an `X-API-Key` header on `/v1` routes, which also accept `?domain=retail|mule|pair`.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/v1/score` | Score one event |
| POST | `/v1/score/batch` | Score up to 1,000 events |
| GET | `/v1/alerts` | List ranked open alerts |
| POST | `/v1/clients/{id}/resolve` | Submit an analyst verdict |
| GET | `/v1/schema` | View the input schema |
| GET | `/health` | Health check |

## 11. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Visualisation | Matplotlib |
| API | FastAPI, Pydantic, Uvicorn |
| Testing | Pytest, HTTPX |
| Interface | HTML, CSS, JavaScript |

## 12. Project Structure

```text
kags-drift/
├── .github/
├── assets/
├── demo/
├── docs/
├── models/
├── model_plots/
├── plots/
├── results/
├── scripts/
├── src/
├── tests/
├── dashboard.html
├── dashboard.json
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
├── requirements.txt
├── visualize_model.py
├── CHANGELOG.md
├── LICENSE
└── README.md
```

## 13. Installation and Setup

### Prerequisites

- Python (developed with 3.11)
- Git
- pip

### Clone the Repository

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd kags-drift
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Tests

```bash
pytest -q
```
