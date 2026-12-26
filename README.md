# Credit Risk Lab

Compare eight classifiers on the same group of customers. Inspect how their rankings change when you give each rating class equal weight.

**[▶ Explore the benchmark](https://amoshu121.github.io/credit-risk-lab/)**　 · 　[Quick start](#run-the-experiment)　 · 　[Features](src/credit_risk_engine/features.py)　 · 　[Checks](https://github.com/amoshu121/credit-risk-lab/actions/workflows/checks.yml)

[![Model scores on the same 48 validation customers](docs/preview.png)](https://amoshu121.github.io/credit-risk-lab/)

*The interactive chart uses the saved scores from a run on 240 fictional customers across eight months.*

### What changes with the metric?

Logistic regression led on macro F1 (**0.798**), just ahead of Extra Trees (**0.790**). With only 48 validation customers, a few predictions can change the ranking. Use the selector to compare the same eight models under different metrics.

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
