"""Package métier pour l'application d'aide à la décision EnergyPulse."""

from energypulse.charts import build_scatter_temp_vs_consumption, build_zone_energy_bar_chart
from energypulse.data_cleaning import (
    DEFAULT_CSV_NAME,
    REQUIRED_COLUMNS,
    DiagnosticReport,
    clean_data,
    diagnose_data,
    load_data,
)
from energypulse.insights import build_factual_observations, build_maintenance_recommendation
from energypulse.kpis import KpiSummary, compute_kpis
from energypulse.modeling import ModelArtifacts, predict_consumption, train_consumption_model

__all__ = [
    "DEFAULT_CSV_NAME",
    "REQUIRED_COLUMNS",
    "DiagnosticReport",
    "KpiSummary",
    "ModelArtifacts",
    "build_factual_observations",
    "build_maintenance_recommendation",
    "build_scatter_temp_vs_consumption",
    "build_zone_energy_bar_chart",
    "clean_data",
    "compute_kpis",
    "diagnose_data",
    "load_data",
    "predict_consumption",
    "train_consumption_model",
]
