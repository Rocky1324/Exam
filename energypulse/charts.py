"""Génération des graphiques légendés avec Matplotlib."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

STATE_STYLE_MAP = {
    "OK": {"color": "#2E8B57", "marker": "o"},
    "ALERTE": {"color": "#E67E22", "marker": "^"},
    "PANNE": {"color": "#C0392B", "marker": "X"},
}


def build_zone_energy_bar_chart(df: pd.DataFrame) -> Figure:
    """Diagramme en barres groupées comparant consommation moyenne et production solaire par zone."""
    grouped = (
        df.groupby("Zone", as_index=False)[["Consommation_kWh", "Production_Solaire_kWh"]]
        .mean()
        .sort_values(by="Consommation_kWh", ascending=False)
    )

    zones = grouped["Zone"].tolist()
    x = np.arange(len(zones))
    width = 0.36

    fig = Figure(figsize=(7.5, 4.6), dpi=110)
    ax = fig.subplots()

    bars_cons = ax.bar(
        x - width / 2,
        grouped["Consommation_kWh"],
        width=width,
        label="Consommation moyenne (kWh)",
        color="#1F4E79",
    )
    bars_solar = ax.bar(
        x + width / 2,
        grouped["Production_Solaire_kWh"],
        width=width,
        label="Production solaire moyenne (kWh)",
        color="#F4B400",
    )

    ax.bar_label(bars_cons, fmt="%.1f", padding=3, fontsize=8)
    ax.bar_label(bars_solar, fmt="%.1f", padding=3, fontsize=8)

    ax.set_title("Consommation moyenne vs production solaire par zone", fontsize=11, pad=12)
    ax.set_xlabel("Zone du bâtiment", fontsize=9.5)
    ax.set_ylabel("Énergie moyenne (kWh)", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(zones, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0, max(grouped["Consommation_kWh"].max(), grouped["Production_Solaire_kWh"].max()) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    return fig


def build_scatter_temp_vs_consumption(df: pd.DataFrame) -> Figure:
    """Nuage de points croisant Temperature_C et Consommation_kWh coloré par Etat_Equipement."""
    fig = Figure(figsize=(7.5, 4.6), dpi=110)
    ax = fig.subplots()

    ordered_states = [s for s in ("OK", "ALERTE", "PANNE") if s in df["Etat_Equipement"].unique()]
    extra_states = sorted(
        s for s in df["Etat_Equipement"].unique() if s not in {"OK", "ALERTE", "PANNE"}
    )

    for state in ordered_states + extra_states:
        subset = df[df["Etat_Equipement"] == state]
        style = STATE_STYLE_MAP.get(state, {"color": "#7F8C8D", "marker": "s"})
        ax.scatter(
            subset["Temperature_C"],
            subset["Consommation_kWh"],
            label=state,
            color=style["color"],
            marker=style["marker"],
            s=75,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.8,
        )

    ax.set_title(
        "Température ambiante vs consommation selon l'état des équipements",
        fontsize=11,
        pad=12,
    )
    ax.set_xlabel("Température (°C)", fontsize=9.5)
    ax.set_ylabel("Consommation (kWh)", fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(title="État équipement", frameon=True, fontsize=8.5, title_fontsize=8.5)

    fig.tight_layout()
    return fig
