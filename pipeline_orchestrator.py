"""
NYT MLOps Platform POC — Pipeline Orchestrator

Demonstrates: CI/CD pipeline for automated model training, validation, canary
deployment, and rollback; MLflow-style model registry with staged promotion;
low-latency inference server with request batching; Airflow DAG integration.
"""
from __future__ import annotations
import time
import math
import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Enums & constants
# ---------------------------------------------------------------------------

class ModelStage(Enum):
    NONE = "None"
    STAGING = "Staging"
    PRODUCTION = "Production"
    ARCHIVED = "Archived"


class PipelineStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


CANARY_TRAFFIC_STEPS = [10, 25, 50, 75, 100]  # percent


# ---------------------------------------------------------------------------
# Model Registry (MLflow-style)
# ---------------------------------------------------------------------------

@dataclass
class ModelVersion:
    name: str
    version: int
    run_id: str
    metrics: Dict[str, float]
    stage: ModelStage = ModelStage.NONE
    tags: Dict[str, str] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "run_id": self.run_id,
            "metrics": self.metrics,
            "stage": self.stage.value,
            "tags": self.tags,
        }


class ModelRegistry:
    """MLflow-style model registry with staged promotion."""

    def __init__(self):
        self._models: Dict[str, List[ModelVersion]] = {}
        self._experiments: Dict[str, List[Dict]] = {}

    def log_run(self, experiment: str, run_id: str, metrics: Dict[str, float], params: Dict[str, Any] = None) -> Dict:
        if experiment not in self._experiments:
            self._experiments[experiment] = []
        entry = {"run_id": run_id, "metrics": metrics, "params": params or {}, "ts": time.time()}
        self._experiments[experiment].append(entry)
        return entry

    def register_model(self, name: str, run_id: str, metrics: Dict[str, float]) -> ModelVersion:
        if name not in self._models:
            self._models[name] = []
        version = len(self._models[name]) + 1
        mv = ModelVersion(name=name, version=version, run_id=run_id, metrics=metrics)
        self._models[name].append(mv)
        return mv

    def transition_stage(self, name: str, version: int, stage: ModelStage) -> ModelVersion:
        mv = self._get_version(name, version)
        mv.stage = stage
        return mv

    def get_production_model(self, name: str) -> Optional[ModelVersion]:
        versions = self._models.get(name, [])
        prod = [v for v in versions if v.stage == ModelStage.PRODUCTION]
        return prod[-1] if prod else None

    def list_versions(self, name: str) -> List[ModelVersion]:
        return list(self._models.get(name, []))

    def get_experiments(self, experiment: str) -> List[Dict]:
        return list(self._experiments.get(experiment, []))

    def _get_version(self, name: str, version: int) -> ModelVersion:
        for mv in self._models.get(name, []):
            if mv.version == version:
                return mv
        raise KeyError(f"Model {name} version {version} not found")


# ---------------------------------------------------------------------------
# Pipeline Stages
# ---------------------------------------------------------------------------

@dataclass
class DataValidationResult:
    passed: bool
    row_count: int
    null_rate: float
    schema_valid: bool
    message: str


@dataclass
class TrainingResult:
    accuracy: float
    precision: float
    recall: float
    f1: float
    run_id: str


@dataclass
class GateResult:
    passed: bool
    gate_name: str
    threshold: float
    actual: float
    message: str


class DataValidator:
    """Validates training data before pipeline execution."""

    def __init__(self, min_rows: int = 100, max_null_rate: float = 0.05):
        self.min_rows = min_rows
        self.max_null_rate = max_null_rate

    def validate(self, data: Dict[str, Any]) -> DataValidationResult:
        row_count = data.get("row_count", 0)
        null_rate = data.get("null_rate", 0.0)
        schema_valid = data.get("schema_valid", True)
        passed = (row_count >= self.min_rows and null_rate <= self.max_null_rate and schema_valid)
        msg = "PASS" if passed else f"FAIL: rows={row_count}, nulls={null_rate:.2%}, schema={schema_valid}"
        return DataValidationResult(passed=passed, row_count=row_count, null_rate=null_rate,
                                    schema_valid=schema_valid, message=msg)


class ModelTrainer:
    """Simulates model training and returns metrics."""

    def train(self, data: Dict[str, Any], hyperparams: Dict[str, Any] = None) -> TrainingResult:
        hp = hyperparams or {}
        # deterministic simulation based on data characteristics
        seed = data.get("quality_score", 0.85)
        lr = hp.get("learning_rate", 0.001)
        accuracy = min(0.99, seed * (1 + lr * 10) * 0.95)
        precision = accuracy * 0.97
        recall = accuracy * 0.95
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        run_id = hashlib.md5(json.dumps({**data, **hp}, sort_keys=True).encode()).hexdigest()[:12]
        return TrainingResult(accuracy=accuracy, precision=precision, recall=recall, f1=f1, run_id=run_id)


class AccuracyGate:
    """Accuracy threshold gate — blocks promotion if below threshold."""

    def __init__(self, min_accuracy: float = 0.80, min_f1: float = 0.75):
        self.min_accuracy = min_accuracy
        self.min_f1 = min_f1

    def check(self, result: TrainingResult) -> GateResult:
        passed = result.accuracy >= self.min_accuracy and result.f1 >= self.min_f1
        msg = f"accuracy={result.accuracy:.3f} f1={result.f1:.3f} thresholds=({self.min_accuracy},{self.min_f1})"
        return GateResult(passed=passed, gate_name="AccuracyGate",
                          threshold=self.min_accuracy, actual=result.accuracy, message=msg)


# ---------------------------------------------------------------------------
# Canary Deployer
# ---------------------------------------------------------------------------

@dataclass
class CanaryStep:
    traffic_pct: int
    error_rate: float
    latency_p99_ms: float
    passed: bool


class CanaryDeployer:
    """Progressive canary rollout with automated rollback."""

    def __init__(self, error_rate_threshold: float = 0.05, latency_threshold_ms: float = 200.0):
        self.error_rate_threshold = error_rate_threshold
        self.latency_threshold_ms = latency_threshold_ms
        self.steps: List[CanaryStep] = []

    def deploy(self, model_version: ModelVersion, traffic_profile: List[Dict]) -> Dict[str, Any]:
        """Execute canary rollout. traffic_profile is list of {traffic_pct, error_rate, latency_ms}."""
        self.steps = []
        rolled_back = False
        final_pct = 0
        for profile in traffic_profile:
            pct = profile["traffic_pct"]
            err = profile.get("error_rate", 0.01)
            lat = profile.get("latency_ms", 50.0)
            passed = (err <= self.error_rate_threshold and lat <= self.latency_threshold_ms)
            step = CanaryStep(traffic_pct=pct, error_rate=err, latency_p99_ms=lat, passed=passed)
            self.steps.append(step)
            if not passed:
                rolled_back = True
                break
            final_pct = pct

        status = PipelineStatus.ROLLED_BACK if rolled_back else PipelineStatus.PASSED
        return {
            "model": model_version.name,
            "version": model_version.version,
            "final_traffic_pct": final_pct,
            "rolled_back": rolled_back,
            "steps": len(self.steps),
            "status": status.value,
        }

    def get_steps(self) -> List[CanaryStep]:
        return list(self.steps)


# ---------------------------------------------------------------------------
# Inference Server
# ---------------------------------------------------------------------------

@dataclass
class InferenceRequest:
    request_id: str
    features: Dict[str, float]
    timestamp: float = field(default_factory=time.time)


@dataclass
class InferenceResponse:
    request_id: str
    prediction: float
    confidence: float
    latency_ms: float
    model_version: int


class InferenceServer:
    """Low-latency inference server with request batching and metrics."""

    def __init__(self, model_name: str, model_version: int = 1, batch_size: int = 32):
        self.model_name = model_name
        self.model_version = model_version
        self.batch_size = batch_size
        self._request_count = 0
        self._total_latency_ms = 0.0
        self._errors = 0

    def predict(self, request: InferenceRequest) -> InferenceResponse:
        start = time.perf_counter()
        # deterministic prediction based on feature sum
        feature_sum = sum(request.features.values())
        prediction = 1.0 / (1.0 + math.exp(-feature_sum * 0.1))
        confidence = abs(prediction - 0.5) * 2
        latency_ms = (time.perf_counter() - start) * 1000 + 0.5  # simulate sub-ms
        self._request_count += 1
        self._total_latency_ms += latency_ms
        return InferenceResponse(
            request_id=request.request_id,
            prediction=prediction,
            confidence=confidence,
            latency_ms=latency_ms,
            model_version=self.model_version,
        )

    def predict_batch(self, requests: List[InferenceRequest]) -> List[InferenceResponse]:
        return [self.predict(r) for r in requests]

    def get_metrics(self) -> Dict[str, Any]:
        avg_lat = self._total_latency_ms / self._request_count if self._request_count > 0 else 0
        return {
            "request_count": self._request_count,
            "avg_latency_ms": round(avg_lat, 3),
            "error_rate": self._errors / self._request_count if self._request_count > 0 else 0,
            "model_version": self.model_version,
        }


# ---------------------------------------------------------------------------
# Airflow DAG Integration
# ---------------------------------------------------------------------------

@dataclass
class DAGTask:
    task_id: str
    operator: str
    depends_on: List[str] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)


class AirflowDAGIntegration:
    """Generates Airflow DAG task definitions for ML training pipelines."""

    def __init__(self, dag_id: str, schedule: str = "0 2 * * *"):
        self.dag_id = dag_id
        self.schedule = schedule
        self.tasks: List[DAGTask] = []

    def add_task(self, task: DAGTask) -> None:
        self.tasks.append(task)

    def build_training_pipeline_dag(self, model_name: str, experiment: str) -> Dict[str, Any]:
        """Generate standard ML training DAG structure."""
        tasks = [
            DAGTask("data_extract", "PythonOperator", [], {"model": model_name}),
            DAGTask("data_validate", "PythonOperator", ["data_extract"], {"experiment": experiment}),
            DAGTask("feature_engineer", "PythonOperator", ["data_validate"], {}),
            DAGTask("model_train", "PythonOperator", ["feature_engineer"], {"model": model_name}),
            DAGTask("accuracy_gate", "PythonOperator", ["model_train"], {"threshold": 0.80}),
            DAGTask("model_register", "PythonOperator", ["accuracy_gate"], {"registry": "mlflow"}),
            DAGTask("canary_deploy", "PythonOperator", ["model_register"], {"steps": CANARY_TRAFFIC_STEPS}),
            DAGTask("promote_production", "PythonOperator", ["canary_deploy"], {}),
        ]
        return {
            "dag_id": self.dag_id,
            "schedule": self.schedule,
            "tasks": [{"task_id": t.task_id, "operator": t.operator, "depends_on": t.depends_on} for t in tasks],
            "task_count": len(tasks),
        }

    def list_tasks(self) -> List[str]:
        return [t.task_id for t in self.tasks]


# ---------------------------------------------------------------------------
# Full Pipeline
# ---------------------------------------------------------------------------

class MLOpsPipeline:
    """End-to-end ML CI/CD pipeline orchestrator."""

    def __init__(self, model_name: str, experiment: str):
        self.model_name = model_name
        self.experiment = experiment
        self.registry = ModelRegistry()
        self.validator = DataValidator()
        self.trainer = ModelTrainer()
        self.accuracy_gate = AccuracyGate()
        self.canary = CanaryDeployer()
        self.status = PipelineStatus.PENDING
        self.stages: List[Dict] = []

    def _record(self, stage: str, result: Any) -> None:
        self.stages.append({"stage": stage, "result": str(result)})

    def run(self, data: Dict[str, Any], hyperparams: Dict[str, Any] = None,
            traffic_profile: List[Dict] = None) -> Dict[str, Any]:
        self.status = PipelineStatus.RUNNING

        # Stage 1: Data validation
        val = self.validator.validate(data)
        self._record("data_validation", val.message)
        if not val.passed:
            self.status = PipelineStatus.FAILED
            return {"status": self.status.value, "failed_at": "data_validation", "stages": self.stages}

        # Stage 2: Training
        train = self.trainer.train(data, hyperparams)
        self._record("training", f"accuracy={train.accuracy:.3f} f1={train.f1:.3f}")
        self.registry.log_run(self.experiment, train.run_id, {"accuracy": train.accuracy, "f1": train.f1})

        # Stage 3: Accuracy gate
        gate = self.accuracy_gate.check(train)
        self._record("accuracy_gate", gate.message)
        if not gate.passed:
            self.status = PipelineStatus.FAILED
            return {"status": self.status.value, "failed_at": "accuracy_gate", "stages": self.stages}

        # Stage 4: Register model
        mv = self.registry.register_model(self.model_name, train.run_id,
                                          {"accuracy": train.accuracy, "f1": train.f1})
        self.registry.transition_stage(self.model_name, mv.version, ModelStage.STAGING)
        self._record("model_registration", f"version={mv.version} stage=Staging")

        # Stage 5: Canary deploy
        profile = traffic_profile or [{"traffic_pct": p, "error_rate": 0.01, "latency_ms": 45} for p in CANARY_TRAFFIC_STEPS]
        deploy_result = self.canary.deploy(mv, profile)
        self._record("canary_deploy", deploy_result)
        if deploy_result["rolled_back"]:
            self.registry.transition_stage(self.model_name, mv.version, ModelStage.ARCHIVED)
            self.status = PipelineStatus.ROLLED_BACK
            return {"status": self.status.value, "failed_at": "canary_deploy", "stages": self.stages}

        # Stage 6: Promote to production
        self.registry.transition_stage(self.model_name, mv.version, ModelStage.PRODUCTION)
        self._record("promotion", f"version={mv.version} stage=Production")
        self.status = PipelineStatus.PASSED
        return {
            "status": self.status.value,
            "model_version": mv.version,
            "accuracy": train.accuracy,
            "stages": self.stages,
        }
