"""Application Streamlit EnergyPulse — Aide à la décision énergétique industrielle."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from energypulse import (
    DEFAULT_CSV_NAME,
    build_factual_observations,
    build_maintenance_recommendation,
    build_scatter_temp_vs_consumption,
    build_zone_energy_bar_chart,
    clean_data,
    compute_kpis,
    diagnose_data,
    load_data,
    predict_consumption,
    train_consumption_model,
)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = APP_DIR / DEFAULT_CSV_NAME


def _render_sidebar_header() -> object | None:
    """Affiche les contrôles de source de données dans la barre latérale."""
    st.sidebar.header("⚙️ Paramètres EnergyPulse")
    uploaded_file = st.sidebar.file_uploader(
        "Charger un autre fichier CSV",
        type=["csv"],
        help="Laissez vide pour utiliser le jeu de données local suivi_energie_atelier_v2.csv.",
    )
    if uploaded_file is not None:
        st.sidebar.success(f"Source active : {uploaded_file.name}")
    else:
        st.sidebar.info(f"Source active : `{DEFAULT_CSV_NAME}`")
    return uploaded_file


def main() -> None:
    """Point d'entrée principal de l'interface Streamlit."""
    st.set_page_config(
        page_title="EnergyPulse — Suivi Énergétique Industriel",
        page_icon="⚡",
        layout="wide",
    )

    st.title("⚡ EnergyPulse — Aide à la décision énergétique")
    st.caption(
        "Tableau de bord local pour le suivi de la consommation électrique, de la production "
        "solaire, de l'état des équipements par zone et de la prévision indicative."
    )

    uploaded_file = _render_sidebar_header()

    # 1. Chargement et aperçu brut
    source = uploaded_file if uploaded_file is not None else DEFAULT_CSV_PATH
    try:
        df_raw = load_data(source)
    except FileNotFoundError:
        st.error(
            f"Fichier par défaut introuvable : `{DEFAULT_CSV_PATH}`. "
            "Importez un fichier CSV via la barre latérale."
        )
        st.stop()
    except ValueError as exc:
        st.error(f"Erreur de schéma CSV : {exc}")
        st.stop()
    except Exception as exc:  # pragma: no cover - garde-fou UI
        st.error(f"Impossible de lire le fichier CSV : {exc}")
        st.stop()

    st.header("1. Chargement et aperçu des données brutes")
    st.write(
        f"Jeu de données chargé : **{len(df_raw)} lignes** et **{len(df_raw.columns)} colonnes** "
        "(aucune modification appliquée à ce stade)."
    )
    st.dataframe(df_raw, width="stretch", height=260)

    # 2. Diagnostic et nettoyage transparent
    st.header("2. Diagnostic d'anomalies et nettoyage traçable")
    report = diagnose_data(df_raw)

    diag_cols = st.columns(4)
    diag_cols[0].metric("Doublons exacts", report.exact_duplicates_count)
    diag_cols[1].metric("Valeurs manquantes (NaN)", report.missing_values_total)
    diag_cols[2].metric(
        "Valeurs aberrantes (≤ 0 kWh)",
        report.aberrant_consumption_count + report.aberrant_solar_count,
    )
    diag_cols[3].metric(
        "Incohérences de casse (ex. ok vs OK)",
        report.case_inconsistencies_count,
    )

    with st.expander("Voir le détail des anomalies détectées avant nettoyage", expanded=False):
        if report.anomalies_detail.empty:
            st.success("Aucune anomalie détectée dans le fichier brut.")
        else:
            st.dataframe(report.anomalies_detail, width="stretch", hide_index=True)

    df_clean, correction_log = clean_data(df_raw)

    st.markdown(
        "**Règles de nettoyage appliquées :** suppression des doublons exacts (`keep='first'`), "
        "standardisation de `Etat_Equipement` en majuscules (`OK`, `ALERTE`, `PANNE`), et "
        "remplacement des valeurs manquantes ou aberrantes (`Consommation_kWh <= 0`, "
        "`Production_Solaire_kWh < 0`) par la **médiane de la zone correspondante** calculée "
        "sur les valeurs valides."
    )

    tab_clean, tab_log = st.tabs(
        [
            f"Tableau nettoyé ({len(df_clean)} lignes)",
            f"Journal des corrections ({len(correction_log)} opérations)",
        ]
    )
    with tab_clean:
        st.dataframe(df_clean, width="stretch", height=280)
    with tab_log:
        if correction_log.empty:
            st.info("Aucune correction nécessaire sur ce jeu de données.")
        else:
            st.dataframe(correction_log, width="stretch", hide_index=True)

    # Filtres interactifs dans la barre latérale
    st.sidebar.divider()
    st.sidebar.subheader("🔍 Filtres d'analyse")

    available_zones = sorted(df_clean["Zone"].unique().tolist())
    available_states = [
        state
        for state in ["OK", "ALERTE", "PANNE"]
        if state in df_clean["Etat_Equipement"].unique()
    ] + sorted(
        state
        for state in df_clean["Etat_Equipement"].unique()
        if state not in {"OK", "ALERTE", "PANNE"}
    )

    selected_zones = st.sidebar.multiselect(
        "Zone(s)",
        options=available_zones,
        default=available_zones,
    )
    selected_states = st.sidebar.multiselect(
        "État de l'équipement",
        options=available_states,
        default=available_states,
    )

    df_filtered = df_clean[
        df_clean["Zone"].isin(selected_zones) & df_clean["Etat_Equipement"].isin(selected_states)
    ].copy()

    # 3. Indicateurs clés (KPI)
    st.header("3. Indicateurs clés (KPI)")
    if df_filtered.empty:
        st.warning(
            "Aucune ligne ne correspond aux filtres sélectionnés dans la barre latérale. "
            "Élargissez votre sélection pour afficher les KPI et les graphiques."
        )
    else:
        st.caption(
            f"Périmètre filtré : **{len(df_filtered)} relevés** sur {len(df_clean)} "
            "après nettoyage."
        )
        kpis = compute_kpis(df_filtered)

        kpi_cols = st.columns(4)
        kpi_cols[0].metric("Consommation totale", f"{kpis.total_consumption_kwh:,.2f} kWh")
        kpi_cols[1].metric(
            "Consommation nette (après solaire)",
            f"{kpis.net_consumption_kwh:,.2f} kWh",
            delta=f"-{kpis.total_solar_kwh:,.2f} kWh solaire",
            delta_color="inverse",
        )
        kpi_cols[2].metric(
            "Taux d'équipements Alerte ou Panne",
            f"{kpis.alert_or_fault_rate_pct:.1f} %",
            delta=f"{kpis.alert_or_fault_count} relevé(s) sur {kpis.row_count}",
            delta_color="off",
        )
        kpi_cols[3].metric("Production solaire totale", f"{kpis.total_solar_kwh:,.2f} kWh")

        st.subheader("Température moyenne par zone")
        if 1 <= len(kpis.mean_temp_by_zone) <= 6:
            temp_cols = st.columns(len(kpis.mean_temp_by_zone))
            for col_widget, (_, row) in zip(temp_cols, kpis.mean_temp_by_zone.iterrows()):
                col_widget.metric(row["Zone"], f"{row['Temperature_Moyenne_C']:.2f} °C")
        else:
            st.dataframe(kpis.mean_temp_by_zone, width="stretch", hide_index=True)

        # 4. Visualisations et interactivité
        st.header("4. Visualisations interactives")
        chart_col_a, chart_col_b = st.columns(2)

        with chart_col_a:
            fig_bar = build_zone_energy_bar_chart(df_filtered)
            st.pyplot(fig_bar, clear_figure=True)
            st.caption(
                "Graphique (a) : comparaison par zone entre la consommation électrique moyenne "
                "et la production solaire moyenne sur le périmètre filtré."
            )

        with chart_col_b:
            fig_scatter = build_scatter_temp_vs_consumption(df_filtered)
            st.pyplot(fig_scatter, clear_figure=True)
            st.caption(
                "Graphique (b) : nuage de points croisant température ambiante et consommation "
                "électrique, coloré selon l'état standardisé de l'équipement."
            )

    # 5. Module Machine Learning (Prévision indicative)
    st.header("5. Module Machine Learning — Prévision indicative")
    st.caption(
        "Modèle `LinearRegression` entraîné sur l'ensemble des données nettoyées "
        f"({len(df_clean)} observations) avec encodage `OneHotEncoder` sur `Zone` et "
        "`Temperature_C` après découpage aléatoire 80 % entraînement / 20 % test."
    )

    try:
        artifacts = train_consumption_model(df_clean, test_ratio=0.2, random_state=42)
    except ValueError as exc:
        st.warning(str(exc))
    else:
        ml_cols = st.columns(4)
        ml_cols[0].metric("Taille entraînement (80 %)", f"{artifacts.train_size} lignes")
        ml_cols[1].metric("Taille test (20 %)", f"{artifacts.test_size} lignes")
        ml_cols[2].metric("Score R² (jeu de test)", f"{artifacts.r2_test:.4f}")
        ml_cols[3].metric("MAE (jeu de test)", f"{artifacts.mae_test:.2f} kWh")

        with st.expander("Détail des prédictions sur le jeu de test", expanded=False):
            st.dataframe(artifacts.evaluation_df, width="stretch", hide_index=True)

        st.subheader("Simulateur interactif de consommation attendue")
        sim_col_1, sim_col_2, sim_col_3 = st.columns([1.2, 1.5, 1.3])

        with sim_col_1:
            sim_zone = st.selectbox("Zone à simuler", options=artifacts.zones)

        zone_temps = df_clean.loc[df_clean["Zone"] == sim_zone, "Temperature_C"]
        default_temp = float(round(zone_temps.median(), 1)) if not zone_temps.empty else round(artifacts.temp_median, 1)
        slider_min = float(min(0.0, round(artifacts.temp_min - 5.0, 1)))
        slider_max = float(max(45.0, round(artifacts.temp_max + 5.0, 1)))

        with sim_col_2:
            sim_temp = st.slider(
                "Température simulée (°C)",
                min_value=slider_min,
                max_value=slider_max,
                value=default_temp,
                step=0.5,
            )

        predicted_kwh = predict_consumption(artifacts.pipeline, sim_zone, sim_temp)
        zone_mean_kwh = float(df_clean.loc[df_clean["Zone"] == sim_zone, "Consommation_kWh"].mean())

        with sim_col_3:
            st.metric(
                "Consommation attendue (prévision)",
                f"{predicted_kwh:.2f} kWh",
                delta=f"{predicted_kwh - zone_mean_kwh:+.2f} kWh vs moy. zone",
                delta_color="inverse",
            )

        st.warning(
            "**Limites du modèle (prévision strictement indicative) :** ce modèle repose sur un "
            f"échantillon fictif de petite taille ({len(df_clean)} relevés nettoyés dont seulement "
            f"{artifacts.test_size} en test). Il n'intègre ni la charge de production réelle, ni "
            "les horaires d'ouverture, ni la saisonnalité, et suppose une relation linéaire identique "
            "de la température sur toutes les zones (sans terme d'interaction). Il ne doit pas "
            "servir seul à dimensionner le réseau ou déclencher des arrêts."
        )

    # 6. Interprétation et esprit critique
    st.header("6. Interprétation et esprit critique")
    observations = build_factual_observations(df_clean)
    for idx, obs in enumerate(observations, start=1):
        st.markdown(f"**Observation factuelle {idx} :** {obs}")

    st.info(build_maintenance_recommendation(df_clean))


if __name__ == "__main__":
    main()
