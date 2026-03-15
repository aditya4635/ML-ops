# Sentinel MLOps: Real-Time Fraud Detection System

A production-grade, end-to-end Machine Learning Operations system designed to detect fraudulent transactions in real-time. This project features high-efficiency ML inference, interpretable predictions via SHAP, continuous performance monitoring, feature drift detection, and a live metrics dashboard.

## Overview

The Sentinel MLOps platform is built to solve industry-standard challenges in transaction fraud detection. It handles severe class imbalance, explains its predictions in human-readable terms, monitors its own performance over time, and alerts on degradation.

### Key Components

- **High-Performance Inference Engine**: A FastAPI-based asynchronous web server that serves an optimized XGBoost model.
- **Explainable AI (XAI)**: Integrated SHAP TreeExplainer that translates feature importance into natural language explanations.
- **Continuous Monitoring**: An automated EvidentAI-based drift detection pipeline combined with an alert service for F1-score degradation.
- **Live Performance Dashboard**: A real-time, dark-themed dashboard built with Chart.js and Vanilla CSS for visualizing system health, metrics, and alerts.
- **Synthetic Data Generation**: Customizable transaction simulation scripts tailored for generating complex, realistic fraud patterns.

## Installation

1. **Clone the Repository**
   ```bash
   git clone https://github.com/your-username/sentinel-mlops.git
   cd sentinel-mlops
   ```

2. **Setup the Virtual Environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### 1. Train the Initial Model
Before running the inference server, generate synthetic data and train the XGBoost model.
```bash
python -m ml.train
```

### 2. Start the Primary API Server
Start the FastAPI inference application.
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 3. Start the Dashboard UI
In a separate terminal, launch the dashboard interface.
```bash
python dashboard/app.py
```

### 4. Run Transaction Simulations
In another terminal, simulate live traffic to populate the database and view live metrics in the dashboard.
```bash
python scripts/simulate.py
```

Navigate to `http://localhost:8050` in your web browser to view the real-time monitoring dashboard.

## API Documentation

The primary inference and monitoring server runs on port 8000. Key endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/predict` | POST | Execute fraud inference on a live transaction and return a SHAP explanation. |
| `/feedback` | POST | Submit ground-truth labels for an existing transaction to evaluate live model performance. |
| `/metrics` | GET | Retrieve overall monitoring and classification metrics (F1-score, precision, recall). |
| `/drift-report` | GET | Analyze recent transactions against training baseline to detect feature drift. |
| `/health` | GET | System health check (database statistics, model load status). |

## Docker Deployment

To launch the system in isolated containers:
```bash
docker-compose up --build
```
This deployment provisions the API application, the Dashboard, and handles environment configuration seamlessly.

## Testing

Run the automated test suite using pytest to validate endpoints, schemas, generated data, and ML pipeline integrity:
```bash
pytest tests/ -v
```

## System Architecture Details

- **Database Layer**: SQLite utilizing WAL journal mode to support highly concurrent read/write operations mapping transactions, predictions, feedback, and active alerts.
- **Machine Learning Core**: XGBoost Classifier designed for high-dimensional numerical and categorical data with automated `scale_pos_weight` calculation for severe class imbalance.
- **Data Schemas**: Strict Pydantic models for incoming data validation, bounding numeric bounds naturally scaling across thousands of dimensions.
- **Drift Logic**: Evaluates Jensen-Shannon distance or analogous statistical shifts (via EvidentlyAI) between the reference model data and the incoming transaction streams.

## License

This project is licensed under the MIT License.
