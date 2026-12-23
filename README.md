# KAGS-DRIFT

### Real-Time Behavioural Drift Detection for Banking Account Takeover

\<p align="center">   \<img src="assets/dashboard-overview\.png" alt="KAGS-DRIFT Dashboard" width="100%"> \</p>

\<p align="center">   A machine learning research prototype for identifying suspicious behavioural changes in banking sessions and detecting potential account takeover activity. \</p>

---

## 1. Overview

**KAGS-DRIFT** is a machine learning-based behavioural drift detection system designed to identify suspicious changes in user activity that may indicate banking account takeover.

Instead of relying only on isolated transactions, the system analyses behavioural patterns and changes over time to identify potentially abnormal activity.

The project explores the use of machine learning, behavioural features, drift analysis and risk scoring to support earlier detection of suspicious account activity.

### Key Highlights

- Behavioural pattern analysis for suspicious account activity.
- Machine learning-based risk classification.
- Behavioural drift and gradual-change detection.
- Detection across multiple simulated scenarios.
- Model comparison and feature importance analysis.
- Dashboard-based visualisation and replay analysis.

## 2. System Architecture

The system follows a pipeline that processes behavioural session data, extracts relevant features, applies trained machine learning models and presents detection results.

\<p align="center">   \<img src="assets/system-architecture.png" alt="KAGS-DRIFT System Architecture" width="100%"> \</p>

*Figure: Overall architecture of the KAGS-DRIFT system.*

## 3. Detection Scenarios

The project evaluates behavioural detection across three scenarios:

| Scenario             | Description                                                                     |
| -------------------- | ------------------------------------------------------------------------------- |
| Retail               | Analyses behavioural changes in simulated retail banking sessions.              |
| Mule                 | Explores suspicious behavioural patterns associated with mule-account activity. |
| Maker-Checker / Pair | Evaluates coordinated or paired behavioural activity.                           |

These scenarios provide different settings for studying behavioural changes and model detection performance.

## 4. Dashboard and Replay Analysis

The dashboard provides a visual interface for exploring model outputs, alerts and behavioural activity.

\<p align="center">
&#x20; \<img src="assets/replay-analysis.png" alt="KAGS-DRIFT Replay and Alert Analysis" width="100%">
\</p>

The dashboard and replay workflow help explore:

- Detection outputs and risk indicators.
- Suspicious behavioural sessions.
- Alert and event information.
- Behavioural changes during session replay.
- Model-generated analysis.

## 5. Model Evaluation

The project compares different model configurations to study their ability to identify behavioural changes across the simulated scenarios.

\<p align="center">
&#x20; \<img src="assets/model-comparison.png" alt="KAGS-DRIFT Model Comparison" width="100%">
\</p>

The evaluation explores:

- Static behavioural detection.
- Full kinematic feature-based detection.
- Creep Guard-based detection.
- Behavioural precursor-based approaches.

The experiments examine how different feature configurations influence detection performance under different behavioural patterns.


## 6. Behavioural Feature Analysis

### Feature Importance

\<p align="center">
&#x20; \<img src="assets/feature-importance.png" alt="Feature Importance Analysis" width="85%">
\</p>

Feature importance analysis helps examine which behavioural variables contribute to the model's predictions.

### Behavioural Drift Analysis

\<p align="center">
&#x20; \<img src="assets/behavioural-drift.png" alt="Behavioural Drift Analysis" width="100%">
\</p>

Behavioural drift visualisations help explore changes in session patterns over time and understand how gradual deviations may be identified.

## 7. Technology Stack

| Category             | Technologies          |
| -------------------- | --------------------- |
| Programming Language | Python                |
| Data Processing      | NumPy, Pandas         |
| Machine Learning     | Scikit-learn          |
| Model Persistence    | Joblib                |
| Visualisation        | Matplotlib            |
| API                  | FastAPI, Pydantic     |
| API Server           | Uvicorn               |
| Testing              | Pytest, HTTPX         |
| Interface            | HTML, CSS, JavaScript |

## 8. Project Structure

```text
kags-drift/
│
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
│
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

## 9. Installation and Setup

### Prerequisites

- Python 3.10 or later (use the version specified by the project configuration if different).
- Git.
- pip.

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


\<p align="center">
&#x20; \<b>KAGS-DRIFT v0.10.0\</b>\<br>
&#x20; Behavioural Intelligence for Account Takeover Detection
\</p>
