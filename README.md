# ⚡ EnergyPulse — Analyse Énergétique Industrielle

Application locale Streamlit d'aide à la décision énergétique à partir du fichier `suivi_energie_atelier_v2.csv`.

## Structure du projet

- `app.py` : Interface principale Streamlit.
- `energypulse/data_cleaning.py` : Chargement CSV, diagnostic d'anomalies et nettoyage traçable.
- `energypulse/kpis.py` : Calcul des indicateurs clés (consommation brute/nette, températures par zone, taux Alerte/Panne).
- `energypulse/charts.py` : Graphiques légendés Matplotlib.
- `energypulse/modeling.py` : Pipeline `OneHotEncoder` + `LinearRegression` (split 80/20) et simulateur.
- `energypulse/insights.py` : Observations factuelles et recommandation prudente de maintenance.

## Exécution locale

```bash
python -m venv .venv
# Sous Windows PowerShell :
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
