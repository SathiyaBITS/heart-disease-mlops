# Heart Disease Prediction - End-to-End MLOps Pipeline

A production-ready machine learning solution to predict heart disease risk using the UCI Heart Disease dataset. Implements full MLOps best practices including experiment tracking, CI/CD, containerization, and cloud deployment.

## Project Overview

- **Dataset**: UCI Heart Disease (303 patients, 14 features)
- **Task**: Binary classification (heart disease: yes/no)
- **Best Model**: Random Forest (Accuracy: 93.44%, ROC-AUC: 95.78%)

## Architecture

GitHub -> CI/CD (GitHub Actions) -> Docker Image -> Kubernetes -> API Endpoint -> Prometheus + Grafana

## Project Structure

- data/ - Dataset (raw + processed)
- src/ - Source code (EDA, training, API)
- tests/ - Unit tests (pytest)
- models/ - Trained models + metadata
- deployment/ - Dockerfile + Kubernetes manifests
- monitoring/ - Prometheus + Grafana configs
- screenshots/ - EDA + training plots
- .github/workflows/ - CI/CD pipeline
- requirements.txt - Python dependencies

## Quick Start

### 1. Setup Environment
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

### 2. Download Data and Train
    python data/download_data.py
    python src/eda.py
    python src/train.py

### 3. View MLflow Dashboard
    mlflow ui
    # Open http://127.0.0.1:5000

### 4. Run Tests
    pytest tests/ -v

### 5. Run API (Docker)
    docker build -t heart-disease-api -f deployment/Dockerfile .
    docker run -p 8000:8000 heart-disease-api

### 6. Test Prediction
    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"age":63,"sex":1,"cp":1,"trestbps":145,"chol":233,"fbs":1,"restecg":2,"thalach":150,"exang":0,"oldpeak":2.3,"slope":3,"ca":0,"thal":6}'

## Model Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression | 86.89% | 81.25% | 92.86% | 86.67% | 94.91% |
| Random Forest (Best) | 93.44% | 90.00% | 96.43% | 93.10% | 95.78% |

## Tech Stack

- ML: scikit-learn, pandas, numpy
- Tracking: MLflow
- API: FastAPI + Uvicorn
- Container: Docker
- Orchestration: Kubernetes
- CI/CD: GitHub Actions
- Monitoring: Prometheus + Grafana
- Testing: pytest + flake8

## Author

SathiyaBITS - BITS Pilani WILP (MLOps Course S2-25_AMLCSZG523)
