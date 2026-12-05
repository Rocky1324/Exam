"""Génération d'observations factuelles et de recommandations prudentes à partir des données."""

from __future__ import annotations

import pandas as pd


def build_factual_observations(df_clean: pd.DataFrame) -> list[str]:
    """Produit deux observations factuelles directement calculées sur le jeu nettoyé."""
    if df_clean.empty:
        return [
            "Aucune donnée disponible pour formuler une observation.",
            "Veuillez vérifier le fichier source chargé.",
        ]

    zone_stats = (
        df_clean.groupby("Zone", as_index=False)
        .agg(
            cons_moy=("Consommation_kWh", "mean"),
            solar_moy=("Production_Solaire_kWh", "mean"),
            temp_moy=("Temperature_C", "mean"),
        )
        .sort_values(by="cons_moy", ascending=False)
    )
    top_zone = zone_stats.iloc[0]
    low_zone = zone_stats.iloc[-1]

    net_ratio_low = (
        (low_zone["solar_moy"] / low_zone["cons_moy"]) * 100.0 if low_zone["cons_moy"] > 0 else 0.0
    )
    net_ratio_top = (
        (top_zone["solar_moy"] / top_zone["cons_moy"]) * 100.0 if top_zone["cons_moy"] > 0 else 0.0
    )
    ratio_top_low = (
        f"{top_zone['cons_moy'] / low_zone['cons_moy']:.1f} fois celle de `{low_zone['Zone']}`"
        if low_zone["cons_moy"] > 0
        else f"nettement supérieure à `{low_zone['Zone']}`"
    )

    obs_1 = (
        f"**Forte hétérogénéité énergétique entre zones :** `{top_zone['Zone']}` présente la "
        f"consommation moyenne la plus élevée ({top_zone['cons_moy']:.1f} kWh pour "
        f"{top_zone['temp_moy']:.1f} °C en moyenne), soit environ {ratio_top_low} "
        f"({low_zone['cons_moy']:.1f} kWh). L'apport solaire moyen couvre environ "
        f"{net_ratio_low:.0f} % de la demande de `{low_zone['Zone']}`, contre "
        f"{net_ratio_top:.0f} % pour `{top_zone['Zone']}`."
    )

    incidents = df_clean[df_clean["Etat_Equipement"].isin(["ALERTE", "PANNE"])]
    if incidents.empty:
        obs_2 = (
            "**Stabilité apparente du parc sur la période :** aucun équipement n'est signalé en "
            "état `ALERTE` ou `PANNE` sur les données nettoyées."
        )
    else:
        zone_max_temps = df_clean.groupby("Zone")["Temperature_C"].max()
        at_zone_peak = sum(
            row["Temperature_C"] >= zone_max_temps[row["Zone"]] - 0.15
            for _, row in incidents.iterrows()
        )
        zones_touchees = ", ".join(sorted(incidents["Zone"].unique()))
        panne_rows = incidents[incidents["Etat_Equipement"] == "PANNE"]
        panne_detail = ""
        if not panne_rows.empty:
            first_panne = panne_rows.iloc[0]
            panne_detail = (
                f" L'unique panne recensée concerne `{first_panne['Zone']}` le "
                f"{first_panne['Date']} à {first_panne['Temperature_C']:.1f} °C."
            )

        obs_2 = (
            f"**Coïncidence entre incidents et pics thermiques locaux :** {len(incidents)} "
            f"relevés sur {len(df_clean)} ({len(incidents) / len(df_clean) * 100:.1f} %) sont en "
            f"état `ALERTE` ou `PANNE` (zones concernées : {zones_touchees}). Sur cet échantillon, "
            f"{at_zone_peak} incident(s) sur {len(incidents)} surviennent exactement au niveau ou à "
            f"moins de 0,15 °C du maximum thermique observé dans leur zone respective.{panne_detail}"
        )

    return [obs_1, obs_2]


def build_maintenance_recommendation(df_clean: pd.DataFrame) -> str:
    """Formule une recommandation prudente de maintenance basée sur les constats observés."""
    incidents = df_clean[df_clean["Etat_Equipement"].isin(["ALERTE", "PANNE"])]
    if incidents.empty:
        return (
            "Maintenir la surveillance préventive courante et instrumenter plus finement les "
            "relevés horaires avant d'ajuster les seuils d'alerte."
        )

    zones_ranked = ", ".join(f"`{z}`" for z in incidents["Zone"].value_counts().index.tolist())
    return (
        f"**Recommandation prudente de maintenance :** planifier en priorité une inspection "
        f"préventive ciblée sur la ventilation, le refroidissement et les organes critiques des "
        f"zones ayant enregistré des états `ALERTE` ou `PANNE` ({zones_ranked}), tout en mettant "
        f"en place des seuils d'alerte thermique adaptés à chaque zone. Avant toute décision "
        f"d'investissement lourd, valider cette piste sur une série temporelle plus longue "
        f"intégrant la charge de production réelle (une corrélation observée sur un court "
        f"historique ne vaut pas causalité)."
    )
