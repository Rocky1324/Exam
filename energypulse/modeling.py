"""Module Machine Learning : régression linéaire pour prévision indicative de consommation."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@dataclass(frozen=True)
class ModelArtifacts:
    """Modèle entraîné et métriques d'évaluation sur le jeu de test."""

    pipeline: Pipeline
    r2_test: float
    mae_test: float
    train_size: int
    test_size: int
    zones: list[str]
    temp_min: float
    temp_max: float
    temp_median: float
    evaluation_df: pd.DataFrame


def train_consumption_model(
    df_clean: pd.DataFrame,
    test_ratio: float = 0.2,
    random_state: int = 42,
) -> ModelArtifacts:
    """Entraîne une régression linéaire (Zone encodée + Temperature_C) après découpage 80/20."""
    if len(df_clean) < 5:
        raise ValueError(
            "Le jeu de données nettoyé contient trop peu de lignes (< 5) pour un découpage train/test."
        )

    X = df_clean[["Zone", "Temperature_C"]].copy()
    y = df_clean["Consommation_kWh"].copy()

    # Respect strict de l'ordre : split avant tout ajustement d'encodeur.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=random_state
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("zone_ohe", OneHotEncoder(handle_unknown="ignore"), ["Zone"]),
            ("temp_num", "passthrough", ["Temperature_C"]),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    r2 = float(r2_score(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))

    eval_df = X_test.copy()
    eval_df["Reel_kWh"] = y_test.values
    eval_df["Predit_kWh"] = y_pred.round(2)
    eval_df["Erreur_Abs_kWh"] = (eval_df["Reel_kWh"] - eval_df["Predit_kWh"]).abs().round(2)

    return ModelArtifacts(
        pipeline=pipeline,
        r2_test=round(r2, 4),
        mae_test=round(mae, 2),
        train_size=int(len(X_train)),
        test_size=int(len(X_test)),
        zones=sorted(df_clean["Zone"].unique().tolist()),
        temp_min=float(df_clean["Temperature_C"].min()),
        temp_max=float(df_clean["Temperature_C"].max()),
        temp_median=float(df_clean["Temperature_C"].median()),
        evaluation_df=eval_df.sort_index(),
    )


def predict_consumption(pipeline: Pipeline, zone: str, temperature_c: float) -> float:
    """Prédit la consommation attendue (kWh) pour une zone et une température données."""
    features = pd.DataFrame([{"Zone": zone, "Temperature_C": float(temperature_c)}])
    prediction = float(pipeline.predict(features)[0])
    return round(prediction, 2)
