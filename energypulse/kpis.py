"""Calcul des indicateurs clés de performance (KPI) énergétiques et de maintenance."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

ALERT_STATES = {"ALERTE", "PANNE"}


@dataclass(frozen=True)
class KpiSummary:
    """Indicateurs clés calculés sur le périmètre sélectionné."""

    row_count: int
    total_consumption_kwh: float
    total_solar_kwh: float
    net_consumption_kwh: float
    alert_or_fault_count: int
    alert_or_fault_rate_pct: float
    mean_temp_by_zone: pd.DataFrame


def compute_kpis(df: pd.DataFrame) -> KpiSummary:
    """Calcule les KPI énergétiques, thermiques et de fiabilité sur un DataFrame nettoyé."""
    if df.empty:
        return KpiSummary(
            row_count=0,
            total_consumption_kwh=0.0,
            total_solar_kwh=0.0,
            net_consumption_kwh=0.0,
            alert_or_fault_count=0,
            alert_or_fault_rate_pct=0.0,
            mean_temp_by_zone=pd.DataFrame(columns=["Zone", "Temperature_Moyenne_C"]),
        )

    total_consumption = float(df["Consommation_kWh"].sum())
    total_solar = float(df["Production_Solaire_kWh"].sum())
    net_consumption = float((df["Consommation_kWh"] - df["Production_Solaire_kWh"]).sum())

    alert_mask = df["Etat_Equipement"].isin(ALERT_STATES)
    alert_count = int(alert_mask.sum())
    alert_rate = (alert_count / len(df)) * 100.0

    mean_temp = (
        df.groupby("Zone", as_index=False)["Temperature_C"]
        .mean()
        .rename(columns={"Temperature_C": "Temperature_Moyenne_C"})
        .sort_values(by="Zone")
        .reset_index(drop=True)
    )
    mean_temp["Temperature_Moyenne_C"] = mean_temp["Temperature_Moyenne_C"].round(2)

    return KpiSummary(
        row_count=int(len(df)),
        total_consumption_kwh=round(total_consumption, 2),
        total_solar_kwh=round(total_solar, 2),
        net_consumption_kwh=round(net_consumption, 2),
        alert_or_fault_count=alert_count,
        alert_or_fault_rate_pct=round(alert_rate, 2),
        mean_temp_by_zone=mean_temp,
    )
