"""Chargement, diagnostic d'anomalies et nettoyage transparent des données énergétiques."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_CSV_NAME = "suivi_energie_atelier_v2.csv"
REQUIRED_COLUMNS = (
    "Date",
    "Zone",
    "Consommation_kWh",
    "Temperature_C",
    "Etat_Equipement",
    "Production_Solaire_kWh",
)
NUMERIC_COLUMNS = ("Consommation_kWh", "Temperature_C", "Production_Solaire_kWh")
CANONICAL_STATES = {"OK", "Alerte", "Panne"}
STANDARD_UPPER_STATES = {"OK", "ALERTE", "PANNE"}


@dataclass(frozen=True)
class DiagnosticReport:
    """Résumé structuré des anomalies détectées dans le jeu de données brut."""

    total_rows: int
    total_columns: int
    exact_duplicates_count: int
    missing_values_total: int
    missing_values_by_column: dict[str, int]
    aberrant_consumption_count: int
    aberrant_solar_count: int
    case_inconsistencies_count: int
    unknown_states_count: int
    anomalies_detail: pd.DataFrame

    @property
    def total_anomalies(self) -> int:
        """Nombre total d'anomalies recensées avant nettoyage."""
        return (
            self.exact_duplicates_count
            + self.missing_values_total
            + self.aberrant_consumption_count
            + self.aberrant_solar_count
            + self.case_inconsistencies_count
            + self.unknown_states_count
        )


def load_data(source: Path | str | Any) -> pd.DataFrame:
    """Charge un fichier CSV (chemin local ou fichier uploadé) et valide son schéma."""
    df = pd.read_csv(source)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            "Colonnes obligatoires manquantes dans le fichier CSV : "
            + ", ".join(missing_cols)
        )

    # Conversion explicite des colonnes numériques sans masquer les valeurs invalides.
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _classify_state_issue(raw_value: Any) -> str | None:
    """Retourne le type d'anomalie sur Etat_Equipement ou None si conforme."""
    if pd.isna(raw_value):
        return None
    text = str(raw_value)
    stripped = text.strip()
    if stripped in CANONICAL_STATES:
        return None if text == stripped else "espaces_superflus"
    if stripped.upper() in STANDARD_UPPER_STATES:
        return "casse_incoherente"
    return "etat_inconnu"


def diagnose_data(df_raw: pd.DataFrame) -> DiagnosticReport:
    """Inspecte le DataFrame brut sans le modifier et recense chaque anomalie."""
    dup_mask = df_raw.duplicated(keep="first")
    missing_by_col = {col: int(df_raw[col].isna().sum()) for col in df_raw.columns}
    missing_total = sum(missing_by_col.values())

    aberrant_cons_mask = df_raw["Consommation_kWh"].notna() & (df_raw["Consommation_kWh"] <= 0)
    aberrant_solar_mask = df_raw["Production_Solaire_kWh"].notna() & (
        df_raw["Production_Solaire_kWh"] < 0
    )

    state_issues = df_raw["Etat_Equipement"].apply(_classify_state_issue)
    case_mask = state_issues.isin(["casse_incoherente", "espaces_superflus"])
    unknown_state_mask = state_issues == "etat_inconnu"

    detail_rows: list[dict[str, Any]] = []

    def _add_detail(idx: int, column: str, anomaly_type: str, value: Any, rule: str) -> None:
        row = df_raw.loc[idx]
        detail_rows.append(
            {
                "Ligne_CSV": int(idx) + 2,
                "Date": row.get("Date", ""),
                "Zone": row.get("Zone", ""),
                "Colonne": column,
                "Type_Anomalie": anomaly_type,
                "Valeur_Brute": "NaN" if pd.isna(value) else str(value),
                "Action_Prevue": rule,
            }
        )

    for idx in df_raw.index[dup_mask]:
        _add_detail(
            idx,
            "Toutes",
            "Doublon exact",
            "Ligne identique",
            "Suppression du doublon (conservation de la 1re occurrence)",
        )

    for col in df_raw.columns:
        for idx in df_raw.index[df_raw[col].isna()]:
            _add_detail(
                idx,
                col,
                "Valeur manquante (NaN)",
                None,
                "Remplacement par la médiane de la zone"
                if col in NUMERIC_COLUMNS
                else "Signalement manuel requis",
            )

    for idx in df_raw.index[aberrant_cons_mask]:
        _add_detail(
            idx,
            "Consommation_kWh",
            "Valeur aberrante (<= 0 kWh)",
            df_raw.loc[idx, "Consommation_kWh"],
            "Remplacement par la médiane de la zone (hors valeurs <= 0)",
        )

    for idx in df_raw.index[aberrant_solar_mask]:
        _add_detail(
            idx,
            "Production_Solaire_kWh",
            "Valeur aberrante (< 0 kWh)",
            df_raw.loc[idx, "Production_Solaire_kWh"],
            "Remplacement par la médiane de la zone (hors valeurs < 0)",
        )

    for idx in df_raw.index[case_mask]:
        _add_detail(
            idx,
            "Etat_Equipement",
            "Incohérence de casse (ex. ok vs OK)",
            df_raw.loc[idx, "Etat_Equipement"],
            "Standardisation en majuscules",
        )

    for idx in df_raw.index[unknown_state_mask]:
        _add_detail(
            idx,
            "Etat_Equipement",
            "Catégorie non standard",
            df_raw.loc[idx, "Etat_Equipement"],
            "Standardisation en majuscules (vérification manuelle conseillée)",
        )

    anomalies_df = pd.DataFrame(detail_rows)
    if not anomalies_df.empty:
        anomalies_df = anomalies_df.sort_values(by=["Ligne_CSV", "Colonne"]).reset_index(drop=True)

    return DiagnosticReport(
        total_rows=int(len(df_raw)),
        total_columns=int(len(df_raw.columns)),
        exact_duplicates_count=int(dup_mask.sum()),
        missing_values_total=int(missing_total),
        missing_values_by_column=missing_by_col,
        aberrant_consumption_count=int(aberrant_cons_mask.sum()),
        aberrant_solar_count=int(aberrant_solar_mask.sum()),
        case_inconsistencies_count=int(case_mask.sum()),
        unknown_states_count=int(unknown_state_mask.sum()),
        anomalies_detail=anomalies_df,
    )


def clean_data(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nettoie les données de manière traçable et retourne (df_clean, journal_corrections)."""
    df = df_raw.copy()
    correction_logs: list[dict[str, Any]] = []

    # 1. Suppression des doublons exacts.
    dup_mask = df.duplicated(keep="first")
    for idx in df.index[dup_mask]:
        row = df.loc[idx]
        correction_logs.append(
            {
                "Ligne_CSV": int(idx) + 2,
                "Date": row.get("Date", ""),
                "Zone": row.get("Zone", ""),
                "Colonne": "Toutes",
                "Anomalie": "Doublon exact",
                "Avant": f"{row.get('Date')} | {row.get('Zone')} | {row.get('Consommation_kWh')} kWh",
                "Apres": "Ligne supprimée",
                "Regle_Appliquee": "drop_duplicates(keep='first')",
            }
        )
    df = df.loc[~dup_mask].copy()

    # 2. Standardisation en majuscules sur Etat_Equipement (et suppression d'espaces éventuels).
    for idx in df.index:
        raw_state = df.loc[idx, "Etat_Equipement"]
        if pd.isna(raw_state):
            continue
        raw_str = str(raw_state)
        normalized = raw_str.strip().upper()
        if raw_str != normalized:
            issue_label = (
                "Incohérence de casse"
                if raw_str.strip() not in CANONICAL_STATES
                else "Standardisation en majuscules"
            )
            correction_logs.append(
                {
                    "Ligne_CSV": int(idx) + 2,
                    "Date": df.loc[idx, "Date"],
                    "Zone": df.loc[idx, "Zone"],
                    "Colonne": "Etat_Equipement",
                    "Anomalie": issue_label,
                    "Avant": raw_str,
                    "Apres": normalized,
                    "Regle_Appliquee": "str.strip().str.upper()",
                }
            )
            df.loc[idx, "Etat_Equipement"] = normalized

    # Nettoyage des espaces éventuels sur Zone sans modifier les noms de zones valides.
    df["Zone"] = df["Zone"].astype(str).str.strip()

    # 3. Identification des valeurs aberrantes (<= 0 kWh pour Consommation_kWh, < 0 pour solaire).
    # On conserve la valeur brute avant remplacement pour le journal, puis on passe en NaN
    # afin qu'elle n'influence pas le calcul de la médiane de la zone.
    aberrant_records: dict[tuple[int, str], tuple[str, float]] = {}

    cons_aberrant_mask = df["Consommation_kWh"].notna() & (df["Consommation_kWh"] <= 0)
    for idx in df.index[cons_aberrant_mask]:
        aberrant_records[(int(idx), "Consommation_kWh")] = (
            "Valeur aberrante (<= 0 kWh)",
            float(df.loc[idx, "Consommation_kWh"]),
        )
        df.loc[idx, "Consommation_kWh"] = float("nan")

    solar_aberrant_mask = df["Production_Solaire_kWh"].notna() & (df["Production_Solaire_kWh"] < 0)
    for idx in df.index[solar_aberrant_mask]:
        aberrant_records[(int(idx), "Production_Solaire_kWh")] = (
            "Valeur aberrante (< 0 kWh)",
            float(df.loc[idx, "Production_Solaire_kWh"]),
        )
        df.loc[idx, "Production_Solaire_kWh"] = float("nan")

    # 4. Imputation des valeurs manquantes ou aberrantes par la médiane de la zone.
    for col in NUMERIC_COLUMNS:
        zone_medians = df.groupby("Zone")[col].median()
        global_median = df[col].median()

        missing_indices = df.index[df[col].isna()]
        for idx in missing_indices:
            zone = df.loc[idx, "Zone"]
            zone_med = zone_medians.get(zone, pd.NA)
            if pd.notna(zone_med):
                imputed_value = round(float(zone_med), 2)
                rule = f"Médiane de la zone {zone}"
            elif pd.notna(global_median):
                imputed_value = round(float(global_median), 2)
                rule = "Médiane globale (zone sans valeur valide)"
            else:
                continue

            if (int(idx), col) in aberrant_records:
                anomaly_label, before_val = aberrant_records[(int(idx), col)]
            else:
                anomaly_label = "Valeur manquante (NaN)"
                before_val = "NaN"

            df.loc[idx, col] = imputed_value
            correction_logs.append(
                {
                    "Ligne_CSV": int(idx) + 2,
                    "Date": df.loc[idx, "Date"],
                    "Zone": zone,
                    "Colonne": col,
                    "Anomalie": anomaly_label,
                    "Avant": str(before_val),
                    "Apres": str(imputed_value),
                    "Regle_Appliquee": rule,
                }
            )

    # Remise à plat de l'index et typage propre pour la suite du pipeline.
    df = df.reset_index(drop=True)
    for col in NUMERIC_COLUMNS:
        df[col] = df[col].astype(float)

    log_df = pd.DataFrame(correction_logs)
    if not log_df.empty:
        log_df = log_df.sort_values(by=["Ligne_CSV", "Colonne"]).reset_index(drop=True)

    return df, log_df
