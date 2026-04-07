"""
NYT MLOps Platform POC — Model Monitor

Demonstrates: production model monitoring including feature drift detection
(PSI, KL-divergence, chi-square), prediction distribution tracking, data
quality gates, Prometheus alert rule generation with SLO burn-rate windows.
"""
from __future__ import annotations
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Drift detection
# ---------------------------------------------------------------------------

class DriftSeverity(Enum):
    NONE = "none"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class DriftResult:
    metric_name: str
    feature: str
    value: float
    threshold_warning: float
    threshold_critical: float
    severity: DriftSeverity
    passed: bool

    @classmethod
    def compute(cls, metric_name: str, feature: str, value: float,
                warn: float, crit: float) -> "DriftResult":
        if value >= crit:
            sev = DriftSeverity.CRITICAL
        elif value >= warn:
            sev = DriftSeverity.WARNING
        else:
            sev = DriftSeverity.NONE
        return cls(metric_name=metric_name, feature=feature, value=round(value, 6),
                   threshold_warning=warn, threshold_critical=crit,
                   severity=sev, passed=(sev == DriftSeverity.NONE))


def psi(reference: List[float], current: List[float], buckets: int = 10) -> float:
    """Population Stability Index."""
    if len(reference) < buckets or len(current) < buckets:
        buckets = max(2, min(len(reference), len(current)))
    min_val = min(min(reference), min(current))
    max_val = max(max(reference), max(current))
    if max_val == min_val:
        return 0.0
    width = (max_val - min_val) / buckets
    ref_counts = [0] * buckets
    cur_counts = [0] * buckets
    for v in reference:
        idx = min(int((v - min_val) / width), buckets - 1)
        ref_counts[idx] += 1
    for v in current:
        idx = min(int((v - min_val) / width), buckets - 1)
        cur_counts[idx] += 1
    eps = 1e-10
    ref_pct = [(c + eps) / len(reference) for c in ref_counts]
    cur_pct = [(c + eps) / len(current) for c in cur_counts]
    return sum((c - r) * math.log(c / r) for r, c in zip(ref_pct, cur_pct))


def kl_divergence(p: List[float], q: List[float], buckets: int = 10) -> float:
    """KL-divergence (discrete approximation)."""
    if len(p) < buckets or len(q) < buckets:
        buckets = max(2, min(len(p), len(q)))
    all_vals = p + q
    min_val, max_val = min(all_vals), max(all_vals)
    if max_val == min_val:
        return 0.0
    width = (max_val - min_val) / buckets
    p_counts = [0] * buckets
    q_counts = [0] * buckets
    for v in p:
        idx = min(int((v - min_val) / width), buckets - 1)
        p_counts[idx] += 1
    for v in q:
        idx = min(int((v - min_val) / width), buckets - 1)
        q_counts[idx] += 1
    eps = 1e-10
    p_prob = [(c + eps) / len(p) for c in p_counts]
    q_prob = [(c + eps) / len(q) for c in q_counts]
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p_prob, q_prob))


def chi_square_stat(reference: List[float], current: List[float], buckets: int = 10) -> float:
    """Chi-square statistic for distribution comparison."""
    if len(reference) < buckets or len(current) < buckets:
        buckets = max(2, min(len(reference), len(current)))
    all_vals = reference + current
    min_val, max_val = min(all_vals), max(all_vals)
    if max_val == min_val:
        return 0.0
    width = (max_val - min_val) / buckets
    ref_counts = [0] * buckets
    cur_counts = [0] * buckets
    for v in reference:
        idx = min(int((v - min_val) / width), buckets - 1)
        ref_counts[idx] += 1
    for v in current:
        idx = min(int((v - min_val) / width), buckets - 1)
        cur_counts[idx] += 1
    eps = 1e-10
    stat = 0.0
    for e, o in zip(ref_counts, cur_counts):
        expected = max(eps, e)
        stat += (o - expected) ** 2 / expected
    return stat


# ---------------------------------------------------------------------------
# Feature Drift Detector
# ---------------------------------------------------------------------------

class FeatureDriftDetector:
    """Detects feature distribution drift using PSI, KL-divergence, chi-square."""

    PSI_WARN = 0.1
    PSI_CRIT = 0.2
    KL_WARN = 0.05
    KL_CRIT = 0.15
    CHI_WARN = 15.0
    CHI_CRIT = 30.0

    def __init__(self):
        self._reference: Dict[str, List[float]] = {}
        self._drift_history: List[Dict] = []

    def set_reference(self, feature: str, values: List[float]) -> None:
        self._reference[feature] = list(values)

    def detect(self, feature: str, current_values: List[float]) -> Dict[str, DriftResult]:
        if feature not in self._reference:
            raise KeyError(f"No reference distribution for feature '{feature}'")
        ref = self._reference[feature]
        results = {
            "psi": DriftResult.compute("psi", feature, psi(ref, current_values), self.PSI_WARN, self.PSI_CRIT),
            "kl_divergence": DriftResult.compute("kl_divergence", feature, kl_divergence(ref, current_values), self.KL_WARN, self.KL_CRIT),
            "chi_square": DriftResult.compute("chi_square", feature, chi_square_stat(ref, current_values), self.CHI_WARN, self.CHI_CRIT),
        }
        self._drift_history.append({"feature": feature, "timestamp": time.time(), "results": {k: v.severity.value for k, v in results.items()}})
        return results

    def is_drifted(self, feature: str, current_values: List[float]) -> bool:
        results = self.detect(feature, current_values)
        return any(r.severity != DriftSeverity.NONE for r in results.values())

    def get_drift_history(self) -> List[Dict]:
        return list(self._drift_history)


# ---------------------------------------------------------------------------
# Prediction Distribution Tracker
# ---------------------------------------------------------------------------

@dataclass
class PredictionStats:
    model_name: str
    window_size: int
    mean: float
    std: float
    p5: float
    p50: float
    p95: float
    positive_rate: float
    timestamp: float = field(default_factory=time.time)


class PredictionTracker:
    """Tracks prediction score distributions over time."""

    def __init__(self, model_name: str, window_size: int = 1000):
        self.model_name = model_name
        self.window_size = window_size
        self._predictions: List[float] = []

    def record(self, predictions: List[float]) -> None:
        self._predictions.extend(predictions)
        if len(self._predictions) > self.window_size:
            self._predictions = self._predictions[-self.window_size:]

    def compute_stats(self) -> Optional[PredictionStats]:
        if not self._predictions:
            return None
        sorted_preds = sorted(self._predictions)
        n = len(sorted_preds)
        mean = sum(sorted_preds) / n
        variance = sum((x - mean) ** 2 for x in sorted_preds) / n
        std = variance ** 0.5

        def percentile(data, p):
            idx = max(0, min(n - 1, int(p / 100 * n)))
            return data[idx]

        return PredictionStats(
            model_name=self.model_name,
            window_size=n,
            mean=round(mean, 4),
            std=round(std, 4),
            p5=round(percentile(sorted_preds, 5), 4),
            p50=round(percentile(sorted_preds, 50), 4),
            p95=round(percentile(sorted_preds, 95), 4),
            positive_rate=round(sum(1 for p in sorted_preds if p >= 0.5) / n, 4),
        )

    def get_predictions(self) -> List[float]:
        return list(self._predictions)


# ---------------------------------------------------------------------------
# Data Quality Gate
# ---------------------------------------------------------------------------

@dataclass
class DataQualityCheck:
    check_name: str
    passed: bool
    value: Any
    expected: Any
    message: str


class DataQualityGate:
    """Data quality checks before inference or training."""

    def __init__(self, max_null_rate: float = 0.01, min_row_count: int = 50,
                 max_feature_zscore: float = 5.0):
        self.max_null_rate = max_null_rate
        self.min_row_count = min_row_count
        self.max_feature_zscore = max_feature_zscore

    def run(self, data: Dict[str, Any]) -> Tuple[bool, List[DataQualityCheck]]:
        checks = []
        row_count = data.get("row_count", 0)
        null_rate = data.get("null_rate", 0.0)
        max_zscore = data.get("max_zscore", 0.0)
        schema_valid = data.get("schema_valid", True)

        checks.append(DataQualityCheck("row_count", row_count >= self.min_row_count,
                                        row_count, f">={self.min_row_count}",
                                        f"Row count {row_count} {'OK' if row_count >= self.min_row_count else 'FAIL'}"))
        checks.append(DataQualityCheck("null_rate", null_rate <= self.max_null_rate,
                                        null_rate, f"<={self.max_null_rate}",
                                        f"Null rate {null_rate:.2%} {'OK' if null_rate <= self.max_null_rate else 'FAIL'}"))
        checks.append(DataQualityCheck("feature_zscore", max_zscore <= self.max_feature_zscore,
                                        max_zscore, f"<={self.max_feature_zscore}",
                                        f"Max z-score {max_zscore} {'OK' if max_zscore <= self.max_feature_zscore else 'FAIL'}"))
        checks.append(DataQualityCheck("schema_valid", schema_valid,
                                        schema_valid, True,
                                        f"Schema {'valid' if schema_valid else 'INVALID'}"))
        all_passed = all(c.passed for c in checks)
        return all_passed, checks


# ---------------------------------------------------------------------------
# Prometheus Alert Rule Generator (SLO burn-rate)
# ---------------------------------------------------------------------------

@dataclass
class SLOBurnRateRule:
    alert_name: str
    slo_name: str
    window: str
    burn_rate: float
    error_budget_pct: float
    severity: str

    def to_yaml(self) -> str:
        return (
            f"- alert: {self.alert_name}\n"
            f"  expr: sum(rate(http_requests_total{{job=~\"{self.slo_name}\",status=~\"5..\"}}[{self.window}])) "
            f"/ sum(rate(http_requests_total{{job=~\"{self.slo_name}\"}}[{self.window}])) > {self.burn_rate / 100:.4f}\n"
            f"  labels:\n    severity: {self.severity}\n    slo: {self.slo_name}\n"
            f"  annotations:\n    summary: 'SLO burn rate {self.burn_rate}x over {self.window}'\n"
        )


class PrometheusAlertGenerator:
    """Generates Prometheus alert rules for model SLO monitoring with multi-window burn-rate."""

    SLO_WINDOWS = [
        ("1h",  14.4, "critical"),
        ("6h",  6.0,  "critical"),
        ("1d",  3.0,  "warning"),
        ("3d",  1.0,  "warning"),
    ]

    def generate_slo_rules(self, model_name: str, slo_target: float = 0.999) -> List[SLOBurnRateRule]:
        error_budget = 1 - slo_target
        rules = []
        for window, multiplier, severity in self.SLO_WINDOWS:
            burn_threshold = error_budget * multiplier * 100
            rules.append(SLOBurnRateRule(
                alert_name=f"ModelSLOBurnRate_{window.upper()}_{model_name.replace('-','_')}",
                slo_name=model_name,
                window=window,
                burn_rate=round(multiplier, 1),
                error_budget_pct=round(burn_threshold, 4),
                severity=severity,
            ))
        return rules

    def generate_drift_alerts(self, model_name: str) -> List[Dict[str, Any]]:
        return [
            {"alert": f"FeatureDriftPSI_{model_name}", "metric": "model_feature_psi",
             "condition": "> 0.2", "severity": "critical"},
            {"alert": f"PredictionDistributionShift_{model_name}", "metric": "model_positive_rate_delta",
             "condition": "> 0.15", "severity": "warning"},
            {"alert": f"DataQualityFailure_{model_name}", "metric": "model_data_quality_gate_failures_total",
             "condition": "> 0", "severity": "critical"},
        ]

    def export_rules_yaml(self, model_name: str, slo_target: float = 0.999) -> str:
        rules = self.generate_slo_rules(model_name, slo_target)
        return "groups:\n- name: model_slo\n  rules:\n" + "".join(r.to_yaml() for r in rules)


# ---------------------------------------------------------------------------
# Model Monitor (top-level coordinator)
# ---------------------------------------------------------------------------

class ModelMonitor:
    """Coordinates feature drift detection, prediction tracking, data quality, and alerting."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.drift_detector = FeatureDriftDetector()
        self.prediction_tracker = PredictionTracker(model_name)
        self.data_quality_gate = DataQualityGate()
        self.alert_generator = PrometheusAlertGenerator()
        self._alert_history: List[Dict] = []

    def set_reference_distribution(self, feature: str, values: List[float]) -> None:
        self.drift_detector.set_reference(feature, values)

    def check_feature_drift(self, feature: str, current_values: List[float]) -> Dict[str, DriftResult]:
        return self.drift_detector.detect(feature, current_values)

    def record_predictions(self, predictions: List[float]) -> PredictionStats:
        self.prediction_tracker.record(predictions)
        return self.prediction_tracker.compute_stats()

    def run_data_quality(self, data: Dict[str, Any]) -> Tuple[bool, List[DataQualityCheck]]:
        return self.data_quality_gate.run(data)

    def get_slo_alert_rules(self, slo_target: float = 0.999) -> List[SLOBurnRateRule]:
        return self.alert_generator.generate_slo_rules(self.model_name, slo_target)

    def get_drift_alerts(self) -> List[Dict]:
        return self.alert_generator.generate_drift_alerts(self.model_name)

    def export_prometheus_config(self, slo_target: float = 0.999) -> str:
        return self.alert_generator.export_rules_yaml(self.model_name, slo_target)
