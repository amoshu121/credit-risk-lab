# Credit Risk Lab

[![Checks](https://github.com/amoshu121/credit-risk-lab/actions/workflows/checks.yml/badge.svg)](https://github.com/amoshu121/credit-risk-lab/actions/workflows/checks.yml)

Compare eight classifiers on a monthly panel, then inspect drift and group-level score distributions. The example generates **240 fictional customers across eight months** from a fixed seed. No customer files are included.

## Run the experiment

Use Python 3.12 or 3.13 in a fresh environment. Generate `demo.csv` once. The generator refuses to overwrite existing data.

```sh
python -m pip install -r requirements.txt
python synthetic.py
python run.py --skip-shap
python -m unittest -v
```

Launch the optional local explorer with `streamlit run app/streamlit_app.py`. Load only models you trained yourself. For tree explanations use `artifacts/xgb_model.joblib`.

## Read the outputs

| Artifact | What to check |
| --- | --- |
| `artifacts/model_benchmark.csv` | Compare macro F1 across classifiers on the same 48 validation customers. |
| `artifacts/group_rates.csv` | Inspect score thresholds by age band together with sample counts. Small groups have high uncertainty. |
| `artifacts/scenarios.csv` | Observe how an artificial score shift changes a simulation. |

The [feature pipeline](src/credit_risk_engine/features.py) builds rolling windows per customer before taking the latest observation. The [stability check](src/credit_risk_engine/stability.py) compares months 1–6 against 7–8 on the full panel. The model comparison uses a stratified customer split. The same validation set ranks the candidates, so a separate test set would be needed for an independent performance estimate.

**Scope.** The target is a synthetic three-class rating. The score estimates membership in the Poor class. Scenario calculations use that score as a proxy. The example cannot establish default probability, lending suitability or fairness.
