"""
Tests for NYT MLOps Platform POC.
Covers: ModelRegistry, DataValidator, ModelTrainer, AccuracyGate,
CanaryDeployer, InferenceServer, AirflowDAGIntegration, MLOpsPipeline,
FeatureDriftDetector (PSI/KL/chi-square), PredictionTracker,
DataQualityGate, PrometheusAlertGenerator, ModelMonitor.
"""
import math
import pytest
from pipeline_orchestrator import (
    ModelRegistry, ModelStage, ModelVersion,
    DataValidator, ModelTrainer, AccuracyGate,
    CanaryDeployer, InferenceServer, InferenceRequest,
    AirflowDAGIntegration, MLOpsPipeline, PipelineStatus,
    CANARY_TRAFFIC_STEPS,
)
from model_monitor import (
    FeatureDriftDetector, DriftSeverity,
    PredictionTracker,
    DataQualityGate,
    PrometheusAlertGenerator, SLOBurnRateRule,
    ModelMonitor,
    psi, kl_divergence, chi_square_stat,
)


# ---------------------------------------------------------------------------
# ModelRegistry tests
# ---------------------------------------------------------------------------

class TestModelRegistry:
    def setup_method(self):
        self.registry = ModelRegistry()

    def test_register_model_increments_version(self):
        mv1 = self.registry.register_model("content_rec", "run1", {"accuracy": 0.90})
        mv2 = self.registry.register_model("content_rec", "run2", {"accuracy": 0.92})
        assert mv1.version == 1
        assert mv2.version == 2

    def test_transition_to_staging(self):
        mv = self.registry.register_model("rec", "r1", {"accuracy": 0.88})
        result = self.registry.transition_stage("rec", mv.version, ModelStage.STAGING)
        assert result.stage == ModelStage.STAGING

    def test_transition_to_production(self):
        mv = self.registry.register_model("rec", "r2", {"accuracy": 0.91})
        self.registry.transition_stage("rec", mv.version, ModelStage.STAGING)
        self.registry.transition_stage("rec", mv.version, ModelStage.PRODUCTION)
        prod = self.registry.get_production_model("rec")
        assert prod is not None
        assert prod.version == mv.version

    def test_no_production_model_returns_none(self):
        self.registry.register_model("newmodel", "r1", {"accuracy": 0.80})
        assert self.registry.get_production_model("newmodel") is None

    def test_log_run_stores_experiment(self):
        self.registry.log_run("exp1", "runA", {"accuracy": 0.85}, {"lr": 0.001})
        runs = self.registry.get_experiments("exp1")
        assert len(runs) == 1
        assert runs[0]["run_id"] == "runA"

    def test_list_versions(self):
        self.registry.register_model("m", "r1", {})
        self.registry.register_model("m", "r2", {})
        assert len(self.registry.list_versions("m")) == 2


# ---------------------------------------------------------------------------
# DataValidator tests
# ---------------------------------------------------------------------------

class TestDataValidator:
    def test_valid_data_passes(self):
        v = DataValidator(min_rows=100, max_null_rate=0.05)
        result = v.validate({"row_count": 500, "null_rate": 0.01, "schema_valid": True})
        assert result.passed is True

    def test_too_few_rows_fails(self):
        v = DataValidator(min_rows=100)
        result = v.validate({"row_count": 50, "null_rate": 0.0, "schema_valid": True})
        assert result.passed is False

    def test_high_null_rate_fails(self):
        v = DataValidator(max_null_rate=0.05)
        result = v.validate({"row_count": 1000, "null_rate": 0.10, "schema_valid": True})
        assert result.passed is False

    def test_invalid_schema_fails(self):
        v = DataValidator()
        result = v.validate({"row_count": 500, "null_rate": 0.0, "schema_valid": False})
        assert result.passed is False


# ---------------------------------------------------------------------------
# AccuracyGate tests
# ---------------------------------------------------------------------------

class TestAccuracyGate:
    def test_above_threshold_passes(self):
        gate = AccuracyGate(min_accuracy=0.80, min_f1=0.75)
        from pipeline_orchestrator import TrainingResult
        r = TrainingResult(accuracy=0.92, precision=0.91, recall=0.90, f1=0.905, run_id="abc")
        result = gate.check(r)
        assert result.passed is True

    def test_below_accuracy_fails(self):
        gate = AccuracyGate(min_accuracy=0.90)
        from pipeline_orchestrator import TrainingResult
        r = TrainingResult(accuracy=0.75, precision=0.74, recall=0.73, f1=0.735, run_id="abc")
        result = gate.check(r)
        assert result.passed is False


# ---------------------------------------------------------------------------
# CanaryDeployer tests
# ---------------------------------------------------------------------------

class TestCanaryDeployer:
    def _make_mv(self):
        return ModelVersion(name="rec", version=1, run_id="r1", metrics={"accuracy": 0.91})

    def test_successful_rollout(self):
        deployer = CanaryDeployer(error_rate_threshold=0.05, latency_threshold_ms=200)
        profile = [{"traffic_pct": p, "error_rate": 0.01, "latency_ms": 45} for p in CANARY_TRAFFIC_STEPS]
        result = deployer.deploy(self._make_mv(), profile)
        assert result["rolled_back"] is False
        assert result["final_traffic_pct"] == 100

    def test_rollback_on_high_error_rate(self):
        deployer = CanaryDeployer(error_rate_threshold=0.05)
        profile = [
            {"traffic_pct": 10, "error_rate": 0.01, "latency_ms": 40},
            {"traffic_pct": 25, "error_rate": 0.08, "latency_ms": 40},  # triggers rollback
            {"traffic_pct": 50, "error_rate": 0.01, "latency_ms": 40},
        ]
        result = deployer.deploy(self._make_mv(), profile)
        assert result["rolled_back"] is True

    def test_rollback_on_high_latency(self):
        deployer = CanaryDeployer(latency_threshold_ms=100)
        profile = [{"traffic_pct": 10, "error_rate": 0.01, "latency_ms": 250}]
        result = deployer.deploy(self._make_mv(), profile)
        assert result["rolled_back"] is True


# ---------------------------------------------------------------------------
# InferenceServer tests
# ---------------------------------------------------------------------------

class TestInferenceServer:
    def test_prediction_in_range(self):
        server = InferenceServer("rec_model", model_version=2)
        req = InferenceRequest(request_id="r1", features={"f1": 0.5, "f2": 1.0})
        resp = server.predict(req)
        assert 0.0 <= resp.prediction <= 1.0

    def test_batch_prediction(self):
        server = InferenceServer("rec_model")
        reqs = [InferenceRequest(request_id=f"r{i}", features={"x": float(i)}) for i in range(5)]
        responses = server.predict_batch(reqs)
        assert len(responses) == 5

    def test_metrics_accumulate(self):
        server = InferenceServer("rec_model")
        for i in range(10):
            server.predict(InferenceRequest(f"r{i}", {"x": float(i)}))
        metrics = server.get_metrics()
        assert metrics["request_count"] == 10
        assert metrics["avg_latency_ms"] >= 0


# ---------------------------------------------------------------------------
# AirflowDAGIntegration tests
# ---------------------------------------------------------------------------

class TestAirflowDAGIntegration:
    def test_build_training_pipeline_dag(self):
        dag = AirflowDAGIntegration("nyt_ml_training")
        result = dag.build_training_pipeline_dag("content_rec", "rec_experiment")
        assert result["task_count"] == 8
        task_ids = [t["task_id"] for t in result["tasks"]]
        assert "data_validate" in task_ids
        assert "canary_deploy" in task_ids
        assert "promote_production" in task_ids


# ---------------------------------------------------------------------------
# MLOpsPipeline end-to-end tests
# ---------------------------------------------------------------------------

class TestMLOpsPipeline:
    def test_successful_pipeline_run(self):
        pipeline = MLOpsPipeline("rec_model", "nyt_experiment")
        data = {"row_count": 1000, "null_rate": 0.001, "schema_valid": True, "quality_score": 0.90}
        result = pipeline.run(data, {"learning_rate": 0.001})
        assert result["status"] == PipelineStatus.PASSED.value
        assert "model_version" in result

    def test_pipeline_fails_on_bad_data(self):
        pipeline = MLOpsPipeline("rec_model", "exp")
        data = {"row_count": 10, "null_rate": 0.5, "schema_valid": False, "quality_score": 0.5}
        result = pipeline.run(data)
        assert result["status"] == PipelineStatus.FAILED.value
        assert result["failed_at"] == "data_validation"

    def test_pipeline_rolls_back_on_canary_failure(self):
        pipeline = MLOpsPipeline("rec_model", "exp")
        data = {"row_count": 1000, "null_rate": 0.0, "schema_valid": True, "quality_score": 0.90}
        bad_profile = [{"traffic_pct": 10, "error_rate": 0.20, "latency_ms": 500}]
        result = pipeline.run(data, traffic_profile=bad_profile)
        assert result["status"] == PipelineStatus.ROLLED_BACK.value


# ---------------------------------------------------------------------------
# Drift detection math tests
# ---------------------------------------------------------------------------

class TestDriftMath:
    def test_psi_identical_distributions_near_zero(self):
        dist = [float(i % 10) for i in range(200)]
        score = psi(dist, dist)
        assert score < 0.05

    def test_psi_different_distributions_positive(self):
        ref = [float(i) for i in range(100)]
        cur = [float(i + 50) for i in range(100)]
        score = psi(ref, cur)
        assert score > 0.0

    def test_kl_divergence_identical_near_zero(self):
        dist = [float(i % 5) for i in range(100)]
        score = kl_divergence(dist, dist)
        assert score < 0.01

    def test_chi_square_identical_near_zero(self):
        dist = [float(i % 10) for i in range(200)]
        score = chi_square_stat(dist, dist)
        assert score < 1.0


# ---------------------------------------------------------------------------
# FeatureDriftDetector tests
# ---------------------------------------------------------------------------

class TestFeatureDriftDetector:
    def test_no_drift_returns_none_severity(self):
        detector = FeatureDriftDetector()
        dist = [float(i % 10) for i in range(300)]
        detector.set_reference("age", dist)
        results = detector.detect("age", dist)
        assert results["psi"].severity == DriftSeverity.NONE

    def test_drift_detected_on_shifted_distribution(self):
        detector = FeatureDriftDetector()
        ref = [float(i) for i in range(200)]
        detector.set_reference("score", ref)
        current = [float(i + 150) for i in range(200)]
        drifted = detector.is_drifted("score", current)
        assert drifted is True

    def test_unknown_feature_raises(self):
        detector = FeatureDriftDetector()
        with pytest.raises(KeyError):
            detector.detect("unknown_feature", [1.0, 2.0])


# ---------------------------------------------------------------------------
# PredictionTracker tests
# ---------------------------------------------------------------------------

class TestPredictionTracker:
    def test_compute_stats(self):
        tracker = PredictionTracker("rec_model", window_size=1000)
        preds = [i / 100.0 for i in range(100)]
        tracker.record(preds)
        stats = tracker.compute_stats()
        assert stats is not None
        assert 0.0 <= stats.mean <= 1.0
        assert stats.window_size == 100

    def test_window_enforced(self):
        tracker = PredictionTracker("m", window_size=50)
        tracker.record([0.5] * 100)
        assert len(tracker.get_predictions()) == 50


# ---------------------------------------------------------------------------
# DataQualityGate tests
# ---------------------------------------------------------------------------

class TestDataQualityGate:
    def test_clean_data_passes_all_checks(self):
        gate = DataQualityGate()
        passed, checks = gate.run({"row_count": 500, "null_rate": 0.0, "max_zscore": 2.0, "schema_valid": True})
        assert passed is True
        assert all(c.passed for c in checks)

    def test_high_null_rate_fails(self):
        gate = DataQualityGate(max_null_rate=0.01)
        passed, checks = gate.run({"row_count": 500, "null_rate": 0.05, "max_zscore": 1.0, "schema_valid": True})
        assert passed is False


# ---------------------------------------------------------------------------
# PrometheusAlertGenerator tests
# ---------------------------------------------------------------------------

class TestPrometheusAlertGenerator:
    def test_generates_four_slo_rules(self):
        gen = PrometheusAlertGenerator()
        rules = gen.generate_slo_rules("content_rec", slo_target=0.999)
        assert len(rules) == 4

    def test_slo_rules_have_correct_fields(self):
        gen = PrometheusAlertGenerator()
        rules = gen.generate_slo_rules("rec", slo_target=0.999)
        for rule in rules:
            assert isinstance(rule, SLOBurnRateRule)
            assert rule.severity in ("critical", "warning")

    def test_export_yaml_contains_alert_keyword(self):
        gen = PrometheusAlertGenerator()
        yaml_output = gen.export_rules_yaml("content_rec")
        assert "alert:" in yaml_output
        assert "groups:" in yaml_output


# ---------------------------------------------------------------------------
# ModelMonitor integration test
# ---------------------------------------------------------------------------

class TestModelMonitor:
    def test_full_monitoring_flow(self):
        monitor = ModelMonitor("nyt_content_rec")
        ref_dist = [float(i % 20) for i in range(500)]
        monitor.set_reference_distribution("click_score", ref_dist)

        # No drift
        results = monitor.check_feature_drift("click_score", ref_dist)
        assert results["psi"].severity == DriftSeverity.NONE

        # Prediction tracking
        preds = [0.3 + (i % 10) * 0.05 for i in range(200)]
        stats = monitor.record_predictions(preds)
        assert stats is not None
        assert stats.model_name == "nyt_content_rec"

        # Data quality
        passed, checks = monitor.run_data_quality(
            {"row_count": 1000, "null_rate": 0.0, "max_zscore": 1.5, "schema_valid": True})
        assert passed is True

        # SLO rules
        rules = monitor.get_slo_alert_rules(slo_target=0.999)
        assert len(rules) == 4

        # Prometheus config export
        config = monitor.export_prometheus_config()
        assert "groups:" in config
