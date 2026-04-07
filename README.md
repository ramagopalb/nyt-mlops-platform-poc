# NYT-Style MLOps Platform POC

A self-contained demonstration of production MLOps engineering patterns aligned with The New York Times ML Ops Engineer role requirements.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    NYT MLOps Platform POC                     │
├──────────────────┬──────────────────┬───────────────────────┤
│  CI/CD Pipeline  │  MLflow Registry  │  Model Monitoring      │
│  Orchestrator    │  & Experiment     │  (Drift + Alerting)    │
│                  │  Tracking         │                        │
├──────────────────┴──────────────────┴───────────────────────┤
│              Inference Server (Low-Latency REST)              │
├─────────────────────────────────────────────────────────────┤
│         Airflow DAG Integration + Model Signing              │
└─────────────────────────────────────────────────────────────┘
```

## Modules

| File | Description |
|------|-------------|
| `pipeline_orchestrator.py` | CI/CD pipeline for automated model training, validation, canary deployment, and rollback |
| `model_monitor.py` | Production model monitoring: feature drift (PSI, KL-divergence, chi-square), data quality gates, Prometheus alert generation |
| `tests/test_mlops.py` | 15+ unit tests covering all core components |

## Key Capabilities Demonstrated

- **CI/CD for ML**: Automated pipeline stages — data validation, training, accuracy gate, canary rollout, production promotion, rollback
- **Model Registry**: MLflow-style experiment tracking, staged model promotion (Staging → Production → Archived)
- **Low-Latency Inference**: REST inference server with request batching and latency tracking
- **Model Monitoring**: Feature drift detection (PSI, KL-divergence, chi-square), prediction distribution tracking, SLO burn-rate alerting
- **Observability**: Prometheus-compatible metrics, alert rule generation, monitoring dashboards
- **Airflow Integration**: DAG task definitions for orchestrated training pipeline runs

## Tech Stack

- Python 3.9+
- MLflow (experiment tracking concepts, self-contained implementation)
- Prometheus alerting (rule generation, no external server required)
- Kubernetes-compatible canary deployment logic
- GitHub Actions CI/CD patterns

## Running the Tests

```bash
pip install -r requirements.txt
python -m pytest tests/ -v -p no:asyncio
```

## Role Alignment (New York Times ML Ops Engineer)

| JD Requirement | Demonstrated |
|---|---|
| CI/CD pipelines for model training, validation, deployment | `pipeline_orchestrator.py` |
| Containerised low-latency inference services | `pipeline_orchestrator.py` InferenceServer |
| Prometheus/Grafana monitoring + data drift | `model_monitor.py` |
| MLflow model registry & experiment tracking | `pipeline_orchestrator.py` ModelRegistry |
| Canary deployment with automated rollback | `pipeline_orchestrator.py` CanaryDeployer |
| Airflow DAG orchestration | `pipeline_orchestrator.py` AirflowDAGIntegration |
